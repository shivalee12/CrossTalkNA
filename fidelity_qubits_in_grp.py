import numpy as np
import matplotlib.pyplot as plt
from braket.timings.time_series import TimeSeries
from braket.ahs.driving_field import DrivingField
from braket.ahs.atom_arrangement import AtomArrangement
from collections import Counter
from braket.ahs.analog_hamiltonian_simulation import AnalogHamiltonianSimulation
from braket.devices import LocalSimulator
import math

def drive_field(time_max = 4e-6 , time_ramp = 1e-7, omega_max = 500e6):

    delta_start = -5 * omega_max
    delta_end = 5 * omega_max

    omega = TimeSeries()
    omega.put(0.0, 0.0)
    omega.put(time_ramp, omega_max)
    omega.put(time_max - time_ramp, omega_max)
    omega.put(time_max, 0.0)

    delta = TimeSeries()
    delta.put(0.0, delta_start)
    delta.put(time_ramp, delta_start)
    delta.put(time_max - time_ramp, delta_end)
    delta.put(time_max, delta_end)

    phi = TimeSeries().put(0.0, 0.0).put(time_max, 0.0)

    drive = DrivingField(
    amplitude=omega,
    phase=phi,
    detuning=delta
    )
    return drive

def plot_drive_field(drive):
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
   
    ax = axes[0]
    time_series = drive.amplitude.time_series
    ax.plot(time_series.times(), time_series.values(), '.-');
    ax.grid()
    ax.set_ylabel('Omega [rad/s]')

    ax = axes[1]
    time_series = drive.detuning.time_series
    ax.plot(time_series.times(), time_series.values(), '.-');
    ax.grid()
    ax.set_ylabel('Delta [rad/s]')

    ax = axes[2]
    time_series = drive.phase.time_series
    # Note: time series of phase is understood as a piecewise constant function
    ax.step(time_series.times(), time_series.values(), '.-', where='post');
    ax.set_ylabel('phi [rad]')
    ax.grid()
    ax.set_xlabel('time [s]')

    plt.show() 

def calculate_Rb_formula(omega_rad, C6 = 5.42e-24):
    # Convert rad/s to Hz
    f_hz = omega_rad / (2 * np.pi)

    # Blockade radius calculation
    Rb = (C6 / f_hz) ** (1/6)

    return Rb/2

# creating n-gons
def ngon(n, R, center,reg):
    xc, yc = center
    d = 2*math.pi/n
    for k in range(n):
        x = xc + R*math.cos(k*d)/2
        y = yc + R*math.sin(k*d)/2
        print(x,y)
        reg.add((x, y))
    return reg

# creating atom arrangement with two n-gons
def two_ngons_register(n,d, R):
    
    reg = AtomArrangement()
    reg = ngon(n, R, center=(0, 0), reg=reg)
    reg = ngon(n, R, center=(d, 0), reg=reg)

    return reg

def plot_register(register, axis_equal=False):
    fig, ax = plt.subplots(1, 1, figsize=(7,7))
    xs, ys = [register.coordinate_list(dim) for dim in (0, 1)]
    ax.plot(xs, ys, 'r.', ms=15)
    if axis_equal:
        ax.set_aspect('equal', adjustable='box')
        ax.margins(y=2)
    for idx, (x, y) in enumerate(zip(xs, ys)):
       ax.text(x, y, f" {idx}", fontsize=12)
    plt.show()  # This will show the plot below in an ipython or jupyter session

# getting counts from AHS results
def get_counts(result):
   
   state_counts = Counter()
   states = ['e', 'u', 'd']
   for shot in result.measurements:
       pre = shot.pre_sequence
       post = shot.post_sequence
       state_idx = np.array(pre) * (1 + np.array(post))
       state = "".join(map(lambda s_idx: states[s_idx], state_idx))
       state_counts.update((state,))
   return dict(state_counts)


   
def has_neighboring_up_states(state):
    # check disjoint pairs: (0,1), (2,3), (4,5), ...
    for i in range(0, len(state) - 1, 2):
        if state[i] == 'u' and state[i+1] == 'u':
            return True
    return False


def number_of_up_states(state):
   return Counter(state)['u']

def plot_counts(counts, top_n=10):
    non_blockaded = []
    blockaded = []
    for state, count in counts.items():
        if not has_neighboring_up_states(state):
            collection = non_blockaded
        else:
            collection = blockaded
        collection.append((state, count, number_of_up_states(state)))

    # sort by counts (descending)
    blockaded.sort(key=lambda _: _[1], reverse=True)
    non_blockaded.sort(key=lambda _: _[1], reverse=True)

    for configurations, name in zip((non_blockaded, blockaded),
                                    ('no neighboring "up" states',
                                     'some neighboring "up" states')):

        # keep only the top_n
        configurations = configurations[:top_n]

        plt.figure(figsize=(14, 3))
        plt.bar(range(len(configurations)), [item[1] for item in configurations])
        plt.xticks(range(len(configurations)))
        plt.gca().set_xticklabels([item[0] for item in configurations], rotation=90)
        plt.ylabel('shots')
        plt.grid(axis='y')
        plt.title(f'Top {top_n} {name} configurations')
        plt.show()


def counts_to_distribution(counts, shots=1_000_000):
    """Convert raw counts dict into probability distribution dict."""
    if shots is None:
        shots = sum(counts.values())
    return {k: v / shots for k, v in counts.items()}

def classical_fidelity(counts_ref, counts_actual):
    """
    Compute fidelity between two measurement distributions.
    counts_ref, counts_actual = dicts mapping bitstrings -> counts
    """
    # Normalize
    p = counts_to_distribution(counts_ref)
    q = counts_to_distribution(counts_actual)

    # Union of outcomes
    all_keys = set(p.keys()).union(q.keys())

    # Compute Bhattacharyya coefficient
    overlap = sum(np.sqrt(p.get(k, 0) * q.get(k, 0)) for k in all_keys)
    return overlap**2

def run_circuit(n,d,Rb,drive, is_reference=False, counts_ref=None):
    register = two_ngons_register(n,d,Rb)

    ahs_program = AnalogHamiltonianSimulation(
       register=register,
       hamiltonian=drive
    )
    device = LocalSimulator("braket_ahs")
    
    result_simulator = device.run(
       ahs_program,
       shots=1_000_000
    ).result()  # Takes about 5 seconds
    counts_actual = get_counts(result_simulator)
    print(f"Counts for {d}:{counts_actual}")
    if not is_reference and counts_ref is not None:
        fidelity = classical_fidelity(counts_ref, counts_actual)
        # fids.append(fidelity)
        print("Fidelity:", fidelity)
        return counts_actual, fidelity, register
    return counts_actual, None, register

omega_rad = 5e6  # 500 Rad/sec
Rb = calculate_Rb_formula(omega_rad)
print(f"Rb = {Rb} um")
drive = drive_field()
plot_drive_field(drive)
counts_ref,_,register_ideal = run_circuit(2,20,Rb,drive,True)
fids=[]
for d in [Rb*0.6, Rb*0.8, Rb, Rb*1.2, Rb*1.5, Rb*2]:
    print(f"Distance: {d} um")
    counts_actual, fidelity, register = run_circuit(2,d,Rb,drive, is_reference=False, counts_ref=counts_ref)
    fids.append(fidelity)
    plot_counts(counts_actual, top_n=10)
plt.plot([Rb*0.6, Rb*0.8, Rb, Rb*1.2, Rb*1.5, Rb*2], fids, 'o-')
# counts_actual, fidelity, register = run_circuit(2,Rb*1.2,Rb,drive, is_reference=False, counts_ref=counts_ref)
# register = two_ngons_register(2,20,Rb)
# plot_register(register, axis_equal=False)
# ahs_program = AnalogHamiltonianSimulation(
#        register=register,
#        hamiltonian=drive
#     )
# device = LocalSimulator("braket_ahs")       
# result_simulator = device.run(
#        ahs_program,
#        shots=1_000_000
#     ).result()  # Takes about 5 seconds
# counts_actual = get_counts(result_simulator)
# plot_counts(counts_actual, top_n=10)