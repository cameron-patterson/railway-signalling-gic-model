import numpy as np
from matplotlib.gridspec import GridSpec
from models import model_test_track
import matplotlib.pyplot as plt


def block_length_currents(trains):
    block_lengths = np.arange(0.1, 3, 0.05)
    e_fields = np.arange(0, 10.1, 2)
    i1 = np.empty(len(block_lengths))
    i2 = np.empty(len(block_lengths))

    plt.rcParams['font.size'] = '12'
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(2, 1)
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])

    for j in range(0, len(e_fields)):
        for i in range(0, len(block_lengths)):
            if trains:
                ax = np.array([49 * 0.8 + block_lengths[i] - 0.01, 49 * 0.8 + block_lengths[i] - 0.01 - 0.0675])
            else:
                ax = []

            outputs = model_test_track(block_length=block_lengths[i], axle_pos_a=ax, axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([e_fields[j]]), y_trac=1.6, y_sig=0.1)
            ia = outputs['i_relays_a']
            i1[i] = ia[49]
            i2[i] = ia[50]

        ax0.plot(block_lengths, i1, label=f'E = {e_fields[j]} V/km')
        ax1.plot(block_lengths, i2, label=f'E = {e_fields[j]} V/km')

        ax1.set_xlabel('Block length (km)')
        ax1.set_ylabel('Relay current (A)')

        ax0.legend()
        ax1.legend()

        ax0.axhline(0.055, color='tomato', linestyle='--')
        ax1.axhline(0.055, color='tomato', linestyle='--')
        ax0.axhline(-0.055, color='tomato', linestyle='--')
        ax1.axhline(-0.055, color='tomato', linestyle='--')

    plt.show()


def block_length_thresholds_rs():
    misoperation_e = np.arange(1, 11, 1)
    length_thresholds = np.array([2.94, 1.99, 1.55, 1.28, 1.09, 0.96, 0.85, 0.77, 0.70, 0.64])

    plt.rcParams['font.size'] = '12'
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(1, 1)
    ax0 = fig.add_subplot(gs[0])
    ax0.plot(length_thresholds, misoperation_e, color='red')
    ax0.set_xlim(0.5, 3)
    ax0.set_ylim(0, 11)
    ax0.set_xlabel('Track circuit length (km)')
    ax0.set_ylabel('Right-side failure misoperation E (V/km)')
    ax0.grid(alpha=0.5)
    plt.show()


def block_length_thresholds_ws():
    misoperation_e_1 = np.arange(-10, 0, 1)
    length_thresholds_1 = np.array([0.210, 0.228, 0.250, 0.280, 0.319, 0.373, 0.456, 0.592, 0.865, 1.693])
    misoperation_e_2 = np.arange(1, 11, 1)
    length_thresholds_2 = np.array([1.673, 0.853, 0.582, 0.448, 0.368, 0.314, 0.276, 0.247, 0.224, 0.207])

    plt.rcParams['font.size'] = '12'
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(1, 1)
    ax0 = fig.add_subplot(gs[0])
    ax0.plot(length_thresholds_1, misoperation_e_1, color='green')
    ax0.plot(length_thresholds_2, misoperation_e_2, color='green')
    ax0.set_ylim(-11, 11)
    ax0.set_yticks(np.arange(-10, 11, 2))
    ax0.set_xlabel('Track circuit length (km)')
    ax0.set_ylabel('Wrong-side failure misoperation E (V/km)')
    ax0.grid(alpha=0.5)
    plt.show()


def e_field_dir():
    plt.rcParams['font.size'] = '12'
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(3, 1, hspace=0)
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[2])
    ax2 = fig.add_subplot(gs[1])

    for e in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
        e_field = e
        bearings = np.arange(0, 365, 5)
        theta = np.deg2rad(bearings)

        exs = e_field * np.cos(theta)
        eys = e_field * np.sin(theta)

        axles = np.array([50*0.8 - 0.01, 50*0.8 - 0.01 - 0.0675])
        axles = np.sort(axles)
        outputs = model_test_track(axle_pos_a=axles, axle_pos_b=[],
                                   ex_uniform=exs, ey_uniform=eys,
                                   y_trac=1.6, y_sig=0.1)
        ia = outputs['i_relays_a']
        i_rs2 = ia[51]
        i_rs = ia[50]
        i_ws = ia[49]

        ax0.plot(np.rad2deg(theta), i_rs, color='green', linestyle='-', zorder=4)
        ax1.plot(np.rad2deg(theta), i_ws, color='red', linestyle='-', zorder=4)
        ax2.plot(np.rad2deg(theta), i_rs2, color='green', linestyle='-', zorder=4)

    for ax in [ax0, ax1, ax2]:
        ax.axhline(0.055, color='tomato', linestyle=":", label='Drop-out current', zorder=5)
        ax.axhline(-0.055, color='tomato', linestyle=":", zorder=5)
        ax.axhline(0.081, color='limegreen', linestyle='--', label='Pick-up current', zorder=5)
        ax.axhline(-0.081, color='limegreen', linestyle='--', zorder=5)
        ax.set_ylim(-0.59, 0.59)
        ax.axvline(90, zorder=3, color='black', alpha=0.2)
        ax.axvline(180, zorder=3, color='black', alpha=0.2)
        ax.axvline(270, zorder=3, color='black', alpha=0.2)
        ax.set_xlim(0, 360)
        ax.set_xticks(np.arange(0, 361, 30))

    text_x = 0.03
    ax0.text(text_x, 0.9, "(a)", transform=ax0.transAxes, horizontalalignment='center', verticalalignment='center')
    ax2.text(text_x, 0.9, "(b)", transform=ax2.transAxes, horizontalalignment='center', verticalalignment='center')
    ax1.text(text_x, 0.9, "(c)", transform=ax1.transAxes, horizontalalignment='center', verticalalignment='center')

    ax1.set_xlabel('Electric field bearing (degrees)')
    ax0.set_ylabel('Unoccupied\nrelay current (A)')
    ax2.set_ylabel('Unoccupied\nrelay current (A)')
    ax1.set_ylabel('Occupied\nrelay current (A)')

    ax0.tick_params(labelbottom=False, which='both', direction='in')
    ax2.tick_params(labelbottom=False, which='both', direction='in')

    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels,
               loc="lower center",
               bbox_to_anchor=(0.5, 0.89),  # just above the top of the grid
               ncol=2)
    fig.align_ylabels([ax0, ax1])

    plt.show()


def signal_rail_leakage_currents(trains):
    if trains:
        ax = np.array([50 * 0.8 - 0.01, 50 * 0.8 - 0.01 - 0.0675])
    else:
        ax = []

    leakages = np.arange(0.01, 1, 0.01)
    e_fields = np.arange(0, 10.1, 2)
    i1 = np.empty(len(leakages))
    i2 = np.empty(len(leakages))

    plt.rcParams['font.size'] = '12'
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(2, 1)
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])

    for j in range(0, len(e_fields)):
        for i in range(0, len(leakages)):
            outputs = model_test_track(axle_pos_a=ax, axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([e_fields[j]]), y_trac=1.6, y_sig=leakages[i])
            ia = outputs['i_relays_a']
            i1[i] = ia[49]
            i2[i] = ia[50]

        ax0.plot(leakages, i1, label=f'E = {e_fields[j]} V/km')
        ax1.plot(leakages, i2, label=f'E = {e_fields[j]} V/km')

        ax1.set_xlabel('Signal rail leakage (S/km)')
        ax1.set_ylabel('Relay current (A)')

        ax0.legend()
        ax1.legend()

        ax0.axhline(0.055, color='tomato', linestyle='--')
        ax1.axhline(0.055, color='tomato', linestyle='--')
        ax0.axhline(-0.055, color='tomato', linestyle='--')
        ax1.axhline(-0.055, color='tomato', linestyle='--')

    plt.show()


def signal_rail_leakage_thresholds_rs():
    misoperation_e = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10.4])
    signal_leakage_thresholds = np.array([1.324, 0.874, 0.615, 0.449, 0.331, 0.246, 0.18, 0.127, 0.083, 0.048, 0.017, 0.0059])

    plt.rcParams['font.size'] = '12'
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(1, 1)
    ax0 = fig.add_subplot(gs[0])

    ax0.plot(signal_leakage_thresholds, misoperation_e, color='red')

    ax0.axvline(0.01, color='orange', linestyle='--', label='Dry (0.01 S/km)')
    ax0.axvline(0.1, color='limegreen', linestyle='-.', label='Moderate (0.1 S/km)')
    ax0.axvline(1, color='cornflowerblue', linestyle=':', label='Wet (1 S/km)')

    ax0.legend()
    ax0.grid(alpha=0.5)

    ax0.set_xlabel('Signal Rail Parallel Admittance (S/km)')
    ax0.set_ylabel('Right-side failure misoperation E (V/km)')

    plt.show()


def signal_rail_leakage_currents_weather_rs():
    e_fields = np.arange(0, 12.1, 0.1)
    ex = np.zeros(len(e_fields))

    plt.rcParams['font.size'] = '12'
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(1, 1)
    ax0 = fig.add_subplot(gs[0])

    outputs = model_test_track(axle_pos_a=[], axle_pos_b=[], ex_uniform=ex, ey_uniform=e_fields, y_trac=1.6, y_sig=0.1)
    ia_moderate = outputs['i_relays_a']
    outputs = model_test_track(axle_pos_a=[], axle_pos_b=[], ex_uniform=ex, ey_uniform=e_fields, y_trac=1.6, y_sig=0.01)
    ia_dry = outputs['i_relays_a']
    outputs = model_test_track(axle_pos_a=[], axle_pos_b=[], ex_uniform=ex, ey_uniform=e_fields, y_trac=1.6, y_sig=1)
    ia_wet = outputs['i_relays_a']

    ax0.plot(e_fields, ia_moderate[50, :], label=f'Moderate (0.1 S/km)', color='limegreen')
    ax0.plot(e_fields, ia_dry[50, :], label=f'Dry (0.01 S/km)', color='orange')
    ax0.plot(e_fields, ia_wet[50, :], label=f'Wet (1 S/km)', color='cornflowerblue')

    ax0.set_xlabel('Electric field strength (V/km)')
    ax0.set_ylabel('Relay current (A)')
    ax0.legend()
    ax0.grid(alpha=0.5)

    ax0.axhline(0.055, color='tomato', linestyle='--')
    ax0.axhline(-0.055, color='tomato', linestyle='--')

    plt.show()


def traction_rail_leakage_two(trains):
    if trains:
        ax = np.array([50 * 0.8 - 0.01, 50 * 0.8 - 0.01 - 0.0675])
    else:
        ax = []

    leakages = np.arange(1, 9, 0.1)
    e_fields = np.arange(-10, 10.1, 2.5)
    i1 = np.empty(len(leakages))
    i2 = np.empty(len(leakages))

    plt.rcParams['font.size'] = '12'
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(2, 1)
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])

    for j in range(0, len(e_fields)):
        for i in range(0, len(leakages)):
            outputs = model_test_track(axle_pos_a=ax, axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([e_fields[j]]), y_trac_individual=leakages[i], y_trac=1.6, y_sig=0.1)
            ia = outputs['i_relays_a']
            i1[i] = ia[49]
            i2[i] = ia[50]

        ax0.plot(leakages, i1, label=f'E = {e_fields[j]} V/km')
        ax1.plot(leakages, i2, label=f'E = {e_fields[j]} V/km')

        ax0.legend()
        ax1.legend()

        ax0.axhline(0.055, color='tomato', linestyle='--')
        ax1.axhline(0.055, color='tomato', linestyle='--')
        ax0.axhline(-0.055, color='tomato', linestyle='--')
        ax1.axhline(-0.055, color='tomato', linestyle='--')

    plt.show()


def traction_rail_leakage_all(trains):
    if trains:
        ax = np.array([50 * 0.8 - 0.01, 50 * 0.8 - 0.01 - 0.0675])
    else:
        ax = []

    leakages = np.arange(1, 9, 0.1)
    e_fields = np.arange(-10, 10.1, 2)
    i1 = np.empty(len(leakages))
    i2 = np.empty(len(leakages))

    plt.rcParams['font.size'] = '12'
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(2, 1)
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])

    for j in range(0, len(e_fields)):
        for i in range(0, len(leakages)):
            outputs = model_test_track(axle_pos_a=ax, axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([e_fields[j]]), y_trac=leakages[i], y_sig=0.1)
            ia = outputs['i_relays_a']
            i1[i] = ia[49]
            i2[i] = ia[50]

        ax0.plot(leakages, i1, label=f'E = {e_fields[j]} V/km')
        ax1.plot(leakages, i2, label=f'E = {e_fields[j]} V/km')

        ax0.legend()
        ax1.legend()

        ax0.set_xlabel('Traction rail parallel admittance (S/km)')
        ax0.set_ylabel('Relay current (A)')
        ax1.set_xlabel('Traction rail parallel admittance (S/km)')
        ax1.set_ylabel('Relay current (A)')

        ax0.axhline(0.081, color='limegreen', linestyle='--')
        ax1.axhline(0.055, color='tomato', linestyle='--')
        ax0.axhline(-0.081, color='limegreen', linestyle='--')
        ax1.axhline(-0.055, color='tomato', linestyle='--')

    plt.show()


def rail_impedance_currents(trains):
    if trains:
        ax = np.array([50 * 0.8 - 0.01, 50 * 0.8 - 0.01 - 0.0675])
    else:
        ax = []

    impedances = np.array([0.0289, 0.035, 0.25])
    e_fields = np.arange(0, 10.1, 2)
    i1 = np.empty(len(impedances))
    i2 = np.empty(len(impedances))

    plt.rcParams['font.size'] = '12'
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(2, 1)
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])

    for j in range(0, len(e_fields)):
        for i in range(0, len(impedances)):
            outputs = model_test_track(axle_pos_a=ax, axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([e_fields[j]]), y_trac=1.6, y_sig=0.1, z_trac=impedances[i], z_sig=impedances[i])
            ia = outputs['i_relays_a']
            i1[i] = ia[49]
            i2[i] = ia[50]

        ax0.plot(impedances, i1, label=f'E = {e_fields[j]} V/km')
        ax1.plot(impedances, i2, label=f'E = {e_fields[j]} V/km')

        ax1.set_xlabel('Rail impedance (ohm/km)')
        ax1.set_ylabel('Relay current (A)')

        ax0.legend()
        ax1.legend()

        ax0.axhline(0.055, color='tomato', linestyle='--')
        ax1.axhline(0.055, color='tomato', linestyle='--')
        ax0.axhline(-0.055, color='tomato', linestyle='--')
        ax1.axhline(-0.055, color='tomato', linestyle='--')

    plt.show()


def rail_impedance_types():
    impedances = np.array([0.0289, 0.035, 0.25])
    e_fields = np.arange(6, 10.1, 0.01)

    plt.rcParams['font.size'] = '12'
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(1, 1)
    ax0 = fig.add_subplot(gs[0])

    outputs = model_test_track(axle_pos_a=[], axle_pos_b=[], ex_uniform=np.zeros(len(e_fields)), ey_uniform=e_fields, y_trac=1.6, y_sig=0.1, z_trac=impedances[1], z_sig=impedances[1])
    ia_weld = outputs['i_relays_a']
    outputs = model_test_track(axle_pos_a=[], axle_pos_b=[], ex_uniform=np.zeros(len(e_fields)), ey_uniform=e_fields, y_trac=1.6, y_sig=0.1, z_trac=impedances[2], z_sig=impedances[2])
    ia_joint = outputs['i_relays_a']

    ax0.plot(e_fields, ia_weld[50, :], label=f'Continuous welded rail')
    ax0.plot(e_fields, ia_joint[50, :], label=f'Jointed rail')

    ax0.set_xlabel('Electric field strength (V/km)')
    ax0.set_ylabel('Relay current (A)')

    ax0.axhline(0.055, color='tomato', linestyle=':', label=f'Drop-out current threshold')
    ax0.axhline(-0.055, color='tomato', linestyle=':')

    ax0.grid(alpha=0.5)
    ax0.legend()

    plt.show()
