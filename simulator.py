"""
Phone Call Simulator with Concurrency and CPS Limits

This simulator models phone call behavior with two constraints:
1. Concurrency limit (C): Maximum number of simultaneous calls
2. CPS limit (calls per second): Maximum number of calls that can start per second
"""

import heapq
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from dataclasses import dataclass
import time


@dataclass
class CallEvent:
    """Represents a call event (ring_end or end)"""

    timestamp: float
    event_type: str  # 'ring_end' or 'end'
    call_id: int

    def __lt__(self, other):
        return self.timestamp < other.timestamp


class PhoneCallSimulator:
    """Simulates phone calls with concurrency and CPS limits"""

    def __init__(
        self,
        total_calls: int,
        concurrency_limit: int,
        cps_limit: int,
        mean_call_duration: float,
        std_call_duration: float,
        mean_ring_duration: float,
        std_ring_duration: float,
        pickup_rate: float,
    ):
        """
        Initialize the simulator

        Args:
            total_calls: Total number of calls to simulate (N)
            concurrency_limit: Maximum concurrent calls (C)
            cps_limit: Maximum calls per second
            mean_call_duration: Mean call duration in seconds (after pickup)
            std_call_duration: Standard deviation of call duration in seconds
            mean_ring_duration: Mean ring duration in seconds (before pickup)
            std_ring_duration: Standard deviation of ring duration in seconds
            pickup_rate: Probability that a call will be picked up (0.0 to 1.0)
        """
        self.total_calls = total_calls
        self.concurrency_limit = concurrency_limit
        self.cps_limit = cps_limit
        self.mean_call_duration = mean_call_duration
        self.std_call_duration = std_call_duration
        self.mean_ring_duration = mean_ring_duration
        self.std_ring_duration = std_ring_duration
        self.pickup_rate = pickup_rate

        # Simulation state
        self.current_time = 0.0
        self.current_concurrency = 0
        self.calls_started = 0
        self.calls_completed = 0

        # Timeline data for visualization
        self.concurrency_timeline = []  # [(timestamp, concurrency)]
        self.cps_timeline = defaultdict(int)  # {second: call_count}

        # Event queue (min heap)
        self.event_queue = []

        # Statistics tracking
        self.total_wait_time = 0.0
        self.max_concurrency = 0
        self.max_cps = 0
        self.time_all_calls_started = 0.0
        self.seconds_hit_cps_limit = (
            set()
        )  # Track unique seconds when CPS limit was hit
        self.blocked_by_cps = 0  # Times we couldn't start a call due to CPS
        self.blocked_by_concurrency = (
            0  # Times we couldn't start a call due to concurrency
        )

        # Ring and pickup statistics
        self.calls_picked_up = 0
        self.calls_not_picked_up = 0
        self.ring_durations = []  # Track all ring durations
        self.call_durations = (
            []
        )  # Track all actual call durations (only picked up calls)
        self.total_ring_time = 0.0
        self.total_talk_time = 0.0

    def generate_ring_duration(self) -> float:
        """Generate a ring duration using normal distribution with minimum 1 second"""
        duration = np.random.normal(self.mean_ring_duration, self.std_ring_duration)
        # Ensure duration is at least 1 second (cannot be 0 or negative)
        return max(1.0, duration)

    def generate_call_duration(self) -> float:
        """Generate a call duration using normal distribution with minimum 1 second"""
        duration = np.random.normal(self.mean_call_duration, self.std_call_duration)
        # Ensure duration is at least 1 second (cannot be 0 or negative)
        return max(1.0, duration)

    def can_start_call(self, current_second: int) -> bool:
        """Check if a new call can start based on concurrency and CPS limits"""
        concurrency_ok = self.current_concurrency < self.concurrency_limit
        cps_ok = self.cps_timeline[current_second] < self.cps_limit
        return concurrency_ok and cps_ok

    def record_concurrency(self, timestamp: float, concurrency: int):
        """Record concurrency at a specific timestamp"""
        self.concurrency_timeline.append((timestamp, concurrency))
        self.max_concurrency = max(self.max_concurrency, concurrency)

    def start_call(self, call_id: int, timestamp: float):
        """Start a new call (begins ring phase)"""
        # Increment concurrency immediately (ring phase counts towards concurrency)
        self.current_concurrency += 1
        self.calls_started += 1

        # Record concurrency change
        self.record_concurrency(timestamp, self.current_concurrency)

        # Track CPS (ring phase counts towards CPS)
        current_second = int(timestamp)
        self.cps_timeline[current_second] += 1
        self.max_cps = max(self.max_cps, self.cps_timeline[current_second])

        # Track if we hit CPS limit
        if self.cps_timeline[current_second] >= self.cps_limit:
            self.seconds_hit_cps_limit.add(current_second)

        # Generate ring duration and schedule ring_end event
        ring_duration = self.generate_ring_duration()
        self.ring_durations.append(ring_duration)
        self.total_ring_time += ring_duration

        ring_end_time = timestamp + ring_duration
        ring_end_event = CallEvent(ring_end_time, "ring_end", call_id)
        heapq.heappush(self.event_queue, ring_end_event)

    def handle_ring_end(self, call_id: int, timestamp: float):
        """Handle end of ring phase - decide if call is picked up"""
        # Randomly decide if call is picked up based on pickup_rate
        is_picked_up = np.random.random() < self.pickup_rate

        if is_picked_up:
            # Call is picked up - generate conversation duration
            self.calls_picked_up += 1
            call_duration = self.generate_call_duration()
            self.call_durations.append(call_duration)
            self.total_talk_time += call_duration

            # Schedule end event after the conversation
            end_time = timestamp + call_duration
            end_event = CallEvent(end_time, "end", call_id)
            heapq.heappush(self.event_queue, end_event)
        else:
            # Call not picked up - end immediately
            self.calls_not_picked_up += 1
            self.end_call(timestamp)

    def end_call(self, timestamp: float):
        """End a call"""
        self.current_concurrency -= 1
        self.calls_completed += 1

        # Record concurrency change
        self.record_concurrency(timestamp, self.current_concurrency)

    def run_simulation(self):
        """Run the complete simulation"""
        print(f"Starting simulation with:")
        print(f"  Total calls: {self.total_calls}")
        print(f"  Concurrency limit: {self.concurrency_limit}")
        print(f"  CPS limit: {self.cps_limit}")
        print(
            f"  Call duration: mean={self.mean_call_duration}s, std={self.std_call_duration}s"
        )
        print(
            f"  Ring duration: mean={self.mean_ring_duration}s, std={self.std_ring_duration}s"
        )
        print(f"  Pickup rate: {self.pickup_rate*100:.1f}%")
        print()

        # Initialize: try to start as many calls as possible at time 0
        calls_to_start = list(range(self.total_calls))
        next_call_id = 0

        # Record initial state
        self.record_concurrency(0.0, 0)

        # Main simulation loop
        while next_call_id < self.total_calls or self.event_queue:
            # Process all events at the current time
            while (
                self.event_queue and self.event_queue[0].timestamp <= self.current_time
            ):
                event = heapq.heappop(self.event_queue)
                if event.event_type == "ring_end":
                    self.handle_ring_end(event.call_id, event.timestamp)
                elif event.event_type == "end":
                    self.end_call(event.timestamp)

            # Try to start new calls
            current_second = int(self.current_time)
            started_this_iteration = False

            while next_call_id < self.total_calls and self.can_start_call(
                current_second
            ):
                self.start_call(next_call_id, self.current_time)
                next_call_id += 1
                started_this_iteration = True

                # Track when all calls have been started
                if (
                    next_call_id == self.total_calls
                    and self.time_all_calls_started == 0
                ):
                    self.time_all_calls_started = self.current_time

            # Track what's blocking us if we couldn't start a call
            if next_call_id < self.total_calls and not self.can_start_call(
                current_second
            ):
                concurrency_ok = self.current_concurrency < self.concurrency_limit
                cps_ok = self.cps_timeline[current_second] < self.cps_limit

                if not concurrency_ok:
                    self.blocked_by_concurrency += 1
                if not cps_ok:
                    self.blocked_by_cps += 1

            # Advance time
            if next_call_id < self.total_calls or self.event_queue:
                if self.event_queue:
                    # Move to next event or next second, whichever comes first
                    next_event_time = self.event_queue[0].timestamp
                    next_second_time = float(current_second + 1)

                    if not started_this_iteration:
                        # If we couldn't start any calls, move time forward
                        self.current_time = min(next_event_time, next_second_time)
                    else:
                        # We started calls, stay at current time to process more if possible
                        if self.can_start_call(current_second):
                            continue
                        else:
                            self.current_time = next_second_time
                else:
                    # No more events, but still have calls to start
                    self.current_time = float(int(self.current_time) + 1)

        # Record final state
        self.record_concurrency(self.current_time, 0)

        print(f"Simulation completed!")
        print(
            f"  Total simulation time: {self.current_time:.2f} seconds ({self.current_time/60:.2f} minutes)"
        )
        print()

    def print_statistics(self):
        """Print simulation statistics"""
        print("=" * 60)
        print("SIMULATION STATISTICS")
        print("=" * 60)
        print()

        print("Configuration:")
        print(f"  Total calls requested: {self.total_calls}")
        print(f"  Concurrency limit: {self.concurrency_limit}")
        print(f"  CPS limit: {self.cps_limit}")
        print(
            f"  Call duration: mean={self.mean_call_duration}s, std={self.std_call_duration}s"
        )
        print(
            f"  Ring duration: mean={self.mean_ring_duration}s, std={self.std_ring_duration}s"
        )
        print(f"  Pickup rate: {self.pickup_rate*100:.1f}%")
        print()

        print("Results:")
        print(f"  Calls started: {self.calls_started}")
        print(f"  Calls completed: {self.calls_completed}")
        print(
            f"  Total simulation time: {self.current_time:.2f} seconds ({self.current_time/60:.2f} minutes)"
        )
        print()

        print("Concurrency Metrics:")
        print(f"  Maximum concurrency reached: {self.max_concurrency}")
        if self.concurrency_timeline:
            avg_concurrency = np.mean([c for _, c in self.concurrency_timeline])
            print(f"  Average concurrency: {avg_concurrency:.2f}")
            print(
                f"  Concurrency utilization: {(avg_concurrency/self.concurrency_limit)*100:.1f}%"
            )
        print()

        print("CPS Metrics:")
        print(f"  Maximum CPS reached: {self.max_cps}")
        if self.cps_timeline:
            # Average CPS only across seconds where calls were started
            avg_cps_active = np.mean(list(self.cps_timeline.values()))
            # Average CPS across entire simulation
            avg_cps_overall = self.total_calls / self.current_time
            print(f"  Average CPS (active seconds only): {avg_cps_active:.2f}")
            print(f"  Average CPS (overall): {avg_cps_overall:.2f}")
            print(f"  Seconds that hit CPS limit: {len(self.seconds_hit_cps_limit)}")
        print()

        print("Pickup Statistics:")
        print(f"  Calls picked up: {self.calls_picked_up}")
        print(f"  Calls not picked up: {self.calls_not_picked_up}")
        if self.calls_started > 0:
            actual_pickup_rate = (self.calls_picked_up / self.calls_started) * 100
            print(f"  Actual pickup rate: {actual_pickup_rate:.1f}%")
        print()

        print("Duration Statistics:")
        if self.ring_durations:
            print(
                f"  Ring duration - Mean: {np.mean(self.ring_durations):.2f}s, Std: {np.std(self.ring_durations):.2f}s"
            )
            print(
                f"  Ring duration - Min: {np.min(self.ring_durations):.2f}s, Max: {np.max(self.ring_durations):.2f}s"
            )
        if self.call_durations:
            print(
                f"  Call duration - Mean: {np.mean(self.call_durations):.2f}s, Std: {np.std(self.call_durations):.2f}s"
            )
            print(
                f"  Call duration - Min: {np.min(self.call_durations):.2f}s, Max: {np.max(self.call_durations):.2f}s"
            )
        print(
            f"  Total ring time: {self.total_ring_time:.2f}s ({self.total_ring_time/60:.2f} min)"
        )
        print(
            f"  Total talk time: {self.total_talk_time:.2f}s ({self.total_talk_time/60:.2f} min)"
        )
        print()

        print("Timing Analysis:")
        print(
            f"  Time to start all calls: {self.time_all_calls_started:.2f}s ({self.time_all_calls_started/60:.2f} min)"
        )
        print(
            f"  Time for all calls to complete: {self.current_time:.2f}s ({self.current_time/60:.2f} min)"
        )
        completion_time = self.current_time - self.time_all_calls_started
        print(
            f"  Time after last call started: {completion_time:.2f}s ({completion_time/60:.2f} min)"
        )
        print()

        # Determine bottleneck with better logic
        # Calculate theoretical minimum times
        min_time_cps = (
            self.total_calls / self.cps_limit
        )  # Time needed to start all calls at max CPS
        # Expected time per call = ring time + (pickup_rate * call time)
        expected_time_per_call = self.mean_ring_duration + (
            self.pickup_rate * self.mean_call_duration
        )
        min_time_concurrency = (
            self.total_calls * expected_time_per_call
        ) / self.concurrency_limit  # Time if concurrency was the only limit

        print("Bottleneck Analysis:")
        print(
            f"  Theoretical min time (CPS limited): {min_time_cps:.2f}s ({min_time_cps/60:.2f} min)"
        )
        print(
            f"  Theoretical min time (Concurrency limited): {min_time_concurrency:.2f}s ({min_time_concurrency/60:.2f} min)"
        )
        print()

        # Show blocking statistics
        total_blocks = self.blocked_by_cps + self.blocked_by_concurrency
        print(f"  Blocking events (times we couldn't start a call):")
        print(f"    - Blocked by CPS limit: {self.blocked_by_cps:,} times")
        print(
            f"    - Blocked by concurrency limit: {self.blocked_by_concurrency:,} times"
        )

        # Determine primary bottleneck based on which limit blocked more
        if total_blocks > 0:
            cps_block_pct = (self.blocked_by_cps / total_blocks) * 100
            conc_block_pct = (self.blocked_by_concurrency / total_blocks) * 100
            print(f"    - CPS blocking: {cps_block_pct:.1f}%")
            print(f"    - Concurrency blocking: {conc_block_pct:.1f}%")
            print()

            if self.blocked_by_concurrency > self.blocked_by_cps:
                print(f"  PRIMARY BOTTLENECK: CONCURRENCY LIMIT")
                print(
                    f"    - Concurrency was the blocking factor {conc_block_pct:.1f}% of the time"
                )
                print(
                    f"    - Couldn't start calls because {self.concurrency_limit} calls were already running"
                )
                print(
                    f"    - CPS limit ({self.cps_limit}/sec) was rarely the constraint"
                )
            elif self.blocked_by_cps > self.blocked_by_concurrency:
                print(f"  PRIMARY BOTTLENECK: CPS LIMIT")
                print(
                    f"    - CPS was the blocking factor {cps_block_pct:.1f}% of the time"
                )
                print(
                    f"    - Couldn't start calls because hit {self.cps_limit} calls/second limit"
                )
                print(
                    f"    - Concurrency limit ({self.concurrency_limit}) was rarely the constraint"
                )
            else:
                print(f"  MIXED BOTTLENECK: Both limits constrained equally")
        else:
            print()
            print(f"  NO BOTTLENECK DETECTED")
            print(f"    - All calls started without hitting limits")
        print()
        print("=" * 60)

    def _aggregate_timeline(self, timestamps, values, window_size):
        """Aggregate timeline data into larger time windows returning max and avg"""
        if not timestamps:
            return [], [], []

        max_time = max(timestamps)
        num_windows = int(np.ceil(max_time / window_size))

        aggregated_times = []
        aggregated_max = []
        aggregated_avg = []

        for i in range(num_windows + 1):
            window_start = i * window_size
            window_end = (i + 1) * window_size

            # Find all values in this window
            window_vals = [
                v for t, v in zip(timestamps, values) if window_start <= t < window_end
            ]

            if window_vals:
                aggregated_times.append(
                    window_start + window_size / 2
                )  # Middle of window
                aggregated_max.append(np.max(window_vals))
                aggregated_avg.append(np.mean(window_vals))

        return aggregated_times, aggregated_max, aggregated_avg

    def _aggregate_cps_timeline(self, cps_timeline, window_size):
        """Aggregate CPS timeline data into larger time windows returning max and avg"""
        if not cps_timeline:
            return [], [], []

        max_second = max(cps_timeline.keys())
        num_windows = int(np.ceil(max_second / window_size))

        aggregated_times = []
        aggregated_max = []
        aggregated_avg = []

        for i in range(num_windows + 1):
            window_start = i * window_size
            window_end = (i + 1) * window_size

            # Sum all CPS values in this window and average
            window_vals = [
                cps_timeline[s]
                for s in range(int(window_start), int(window_end))
                if s in cps_timeline
            ]

            if window_vals:
                aggregated_times.append(
                    window_start + window_size / 2
                )  # Middle of window
                aggregated_max.append(np.max(window_vals))
                aggregated_avg.append(np.mean(window_vals))

        return aggregated_times, aggregated_max, aggregated_avg

    def _determine_window_size(self, total_time):
        """Determine appropriate window size based on total simulation time"""
        if total_time < 60:
            return 1  # 1 second windows for < 1 minute
        elif total_time < 600:
            return 5  # 5 second windows for < 10 minutes
        elif total_time < 3600:
            return 10  # 10 second windows for < 1 hour
        elif total_time < 7200:
            return 30  # 30 second windows for < 2 hours
        else:
            return 60  # 1 minute windows for longer simulations

    def plot_timelines(self, save_files: bool = True, show_plot: bool = True):
        """Plot concurrency and CPS timelines"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

        # Determine appropriate window size for aggregation
        window_size = self._determine_window_size(self.current_time)

        # Plot 1: Concurrency over time
        if self.concurrency_timeline:
            timestamps, concurrency_values = zip(*self.concurrency_timeline)

            # Aggregate data for better readability
            agg_times, agg_max, agg_avg = self._aggregate_timeline(
                timestamps, concurrency_values, window_size
            )

            # Plot max line (peak concurrency in each window)
            ax1.plot(
                agg_times, agg_max, linewidth=2, color="#2E86AB", label="Max", alpha=0.9
            )
            # Plot avg line (average concurrency in each window)
            ax1.plot(
                agg_times,
                agg_avg,
                linewidth=2,
                color="#06A77D",
                label="Avg",
                alpha=0.9,
                linestyle="-",
            )

            # Fill between max and avg to show variance
            ax1.fill_between(agg_times, agg_avg, agg_max, alpha=0.2, color="#2E86AB")

            # Concurrency limit line
            ax1.axhline(
                y=self.concurrency_limit,
                color="red",
                linestyle="--",
                linewidth=2,
                label=f"Limit ({self.concurrency_limit})",
            )

            ax1.set_xlabel("Time (seconds)", fontsize=12)
            ax1.set_ylabel("Concurrent Calls", fontsize=12)

            # Add window size to title
            title = f"Concurrency Over Time (window: {window_size}s)"
            ax1.set_title(title, fontsize=14, fontweight="bold")
            ax1.grid(True, alpha=0.3)
            ax1.legend(fontsize=10, loc="best")

            # Add statistics box
            max_conc = self.max_concurrency
            avg_conc = np.mean(concurrency_values)
            stats_text = f"Max: {max_conc}\nAvg: {avg_conc:.1f}"
            ax1.text(
                0.98,
                0.02,
                stats_text,
                transform=ax1.transAxes,
                fontsize=10,
                verticalalignment="bottom",
                horizontalalignment="right",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
            )

        # Plot 2: CPS over time
        if self.cps_timeline:
            # Aggregate CPS data for better readability
            agg_times, agg_max, agg_avg = self._aggregate_cps_timeline(
                self.cps_timeline, window_size
            )

            # Plot max line (peak CPS in each window)
            ax2.plot(
                agg_times, agg_max, linewidth=2, color="#A23B72", label="Max", alpha=0.9
            )
            # Plot avg line (average CPS in each window)
            ax2.plot(
                agg_times,
                agg_avg,
                linewidth=2,
                color="#F18F01",
                label="Avg",
                alpha=0.9,
                linestyle="-",
            )

            # Fill between max and avg to show variance
            ax2.fill_between(agg_times, agg_avg, agg_max, alpha=0.2, color="#A23B72")

            # CPS limit line
            ax2.axhline(
                y=self.cps_limit,
                color="red",
                linestyle="--",
                linewidth=2,
                label=f"Limit ({self.cps_limit})",
            )

            ax2.set_xlabel("Time (seconds)", fontsize=12)
            ax2.set_ylabel("Calls Started Per Second", fontsize=12)

            # Add window size to title
            title = f"CPS (Calls Per Second) Over Time (window: {window_size}s)"
            ax2.set_title(title, fontsize=14, fontweight="bold")
            ax2.grid(True, alpha=0.3)
            ax2.legend(fontsize=10, loc="best")

            # Add statistics box
            seconds = sorted(self.cps_timeline.keys())
            cps_values = [self.cps_timeline[s] for s in seconds]
            max_cps = max(cps_values)
            avg_cps = np.mean(cps_values)
            stats_text = f"Max: {max_cps}\nAvg: {avg_cps:.1f}"
            ax2.text(
                0.02,
                0.02,
                stats_text,
                transform=ax2.transAxes,
                fontsize=10,
                verticalalignment="bottom",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
            )

        plt.tight_layout()

        # Save to files
        if save_files:
            concurrency_file = "concurrency_timeline.png"
            cps_file = "cps_timeline.png"
            combined_file = "simulation_results.png"

            # Save combined plot
            plt.savefig(combined_file, dpi=300, bbox_inches="tight")
            print(f"Combined chart saved to: {combined_file}")

            # Save individual plots
            fig1, ax_conc = plt.subplots(figsize=(14, 6))
            if self.concurrency_timeline:
                timestamps, concurrency_values = zip(*self.concurrency_timeline)

                # Aggregate data for better readability
                agg_times, agg_max, agg_avg = self._aggregate_timeline(
                    timestamps, concurrency_values, window_size
                )

                # Plot max line (peak concurrency in each window)
                ax_conc.plot(
                    agg_times,
                    agg_max,
                    linewidth=2,
                    color="#2E86AB",
                    label="Max",
                    alpha=0.9,
                )
                # Plot avg line (average concurrency in each window)
                ax_conc.plot(
                    agg_times,
                    agg_avg,
                    linewidth=2,
                    color="#06A77D",
                    label="Avg",
                    alpha=0.9,
                    linestyle="-",
                )

                # Fill between max and avg to show variance
                ax_conc.fill_between(
                    agg_times, agg_avg, agg_max, alpha=0.2, color="#2E86AB"
                )

                # Concurrency limit line
                ax_conc.axhline(
                    y=self.concurrency_limit,
                    color="red",
                    linestyle="--",
                    linewidth=2,
                    label=f"Limit ({self.concurrency_limit})",
                )

                ax_conc.set_xlabel("Time (seconds)", fontsize=12)
                ax_conc.set_ylabel("Concurrent Calls", fontsize=12)

                # Add window size to title
                title = f"Concurrency Over Time (window: {window_size}s)"
                ax_conc.set_title(title, fontsize=14, fontweight="bold")
                ax_conc.grid(True, alpha=0.3)
                ax_conc.legend(fontsize=10, loc="best")
                max_conc = self.max_concurrency
                avg_conc = np.mean(concurrency_values)
                stats_text = f"Max: {max_conc}\nAvg: {avg_conc:.1f}"
                ax_conc.text(
                    0.98,
                    0.02,
                    stats_text,
                    transform=ax_conc.transAxes,
                    fontsize=10,
                    verticalalignment="bottom",
                    horizontalalignment="right",
                    bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
                )
            plt.tight_layout()
            plt.savefig(concurrency_file, dpi=300, bbox_inches="tight")
            print(f"Concurrency chart saved to: {concurrency_file}")
            plt.close(fig1)

            fig2, ax_cps = plt.subplots(figsize=(14, 6))
            if self.cps_timeline:
                # Aggregate CPS data for better readability
                agg_times, agg_max, agg_avg = self._aggregate_cps_timeline(
                    self.cps_timeline, window_size
                )

                # Plot max line (peak CPS in each window)
                ax_cps.plot(
                    agg_times,
                    agg_max,
                    linewidth=2,
                    color="#A23B72",
                    label="Max",
                    alpha=0.9,
                )
                # Plot avg line (average CPS in each window)
                ax_cps.plot(
                    agg_times,
                    agg_avg,
                    linewidth=2,
                    color="#F18F01",
                    label="Avg",
                    alpha=0.9,
                    linestyle="-",
                )

                # Fill between max and avg to show variance
                ax_cps.fill_between(
                    agg_times, agg_avg, agg_max, alpha=0.2, color="#A23B72"
                )

                # CPS limit line
                ax_cps.axhline(
                    y=self.cps_limit,
                    color="red",
                    linestyle="--",
                    linewidth=2,
                    label=f"Limit ({self.cps_limit})",
                )

                ax_cps.set_xlabel("Time (seconds)", fontsize=12)
                ax_cps.set_ylabel("Calls Started Per Second", fontsize=12)

                # Add window size to title
                title = f"CPS (Calls Per Second) Over Time (window: {window_size}s)"
                ax_cps.set_title(title, fontsize=14, fontweight="bold")
                ax_cps.grid(True, alpha=0.3)
                ax_cps.legend(fontsize=10, loc="best")

                # Statistics based on original data
                seconds = sorted(self.cps_timeline.keys())
                cps_values = [self.cps_timeline[s] for s in seconds]
                max_cps = max(cps_values)
                avg_cps = np.mean(cps_values)
                stats_text = f"Max: {max_cps}\nAvg: {avg_cps:.1f}"
                ax_cps.text(
                    0.02,
                    0.02,
                    stats_text,
                    transform=ax_cps.transAxes,
                    fontsize=10,
                    verticalalignment="bottom",
                    bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
                )
            plt.tight_layout()
            plt.savefig(cps_file, dpi=300, bbox_inches="tight")
            print(f"CPS chart saved to: {cps_file}")
            plt.close(fig2)

        # Show plot
        if show_plot:
            plt.figure(fig.number)
            plt.show()


def run_simulation(
    total_calls: int = 10000,
    concurrency_limit: int = 100,
    cps_limit: int = 10,
    mean_call_duration: float = 60.0,
    std_call_duration: float = 10.0,
    mean_ring_duration: float = 5.0,
    std_ring_duration: float = 1.0,
    pickup_rate: float = 0.8,
    save_plots: bool = True,
    show_plots: bool = True,
):
    """
    Run a phone call simulation

    Args:
        total_calls: Total number of calls to simulate (N)
        concurrency_limit: Maximum concurrent calls (C)
        cps_limit: Maximum calls per second
        mean_call_duration: Mean call duration in seconds (after pickup)
        std_call_duration: Standard deviation of call duration in seconds
        mean_ring_duration: Mean ring duration in seconds (before pickup)
        std_ring_duration: Standard deviation of ring duration in seconds
        pickup_rate: Probability that a call will be picked up (0.0 to 1.0)
        save_plots: Whether to save plot files
        show_plots: Whether to display plots in window
    """
    # Create simulator
    simulator = PhoneCallSimulator(
        total_calls=total_calls,
        concurrency_limit=concurrency_limit,
        cps_limit=cps_limit,
        mean_call_duration=mean_call_duration,
        std_call_duration=std_call_duration,
        mean_ring_duration=mean_ring_duration,
        std_ring_duration=std_ring_duration,
        pickup_rate=pickup_rate,
    )

    # Run simulation
    start_time = time.time()
    simulator.run_simulation()
    end_time = time.time()

    # Print statistics
    simulator.print_statistics()
    print(f"\nSimulation runtime: {end_time - start_time:.2f} seconds")
    print()

    # Plot results
    simulator.plot_timelines(save_files=save_plots, show_plot=show_plots)


if __name__ == "__main__":
    # Example usage with default parameters
    print("Phone Call Simulator")
    print("=" * 60)
    print()

    # Run with example parameters
    run_simulation(
        total_calls=400 * 1000,  # 400k calls
        concurrency_limit=100,  # Max 100 concurrent calls
        cps_limit=16,  # Max 16 calls per second
        mean_call_duration=10.0,  # Average call duration: 10 seconds
        std_call_duration=20.0,  # Standard deviation: 20 seconds
        mean_ring_duration=5.0,  # Average ring duration: 5 seconds
        std_ring_duration=1.0,  # Standard deviation: 1 second
        pickup_rate=0.8,  # 80% pickup rate
        save_plots=True,  # Save charts to files
        show_plots=True,  # Display charts in window
    )
