import numpy as np
from matplotlib.gridspec import GridSpec
from models import model_test_track
import matplotlib.pyplot as plt


def block_length_v_leakage():
    block_lengths = np.arange(0.1, 2.05, 0.05)
    i1 = np.empty(len(block_lengths))

    plt.rcParams['font.size'] = '12'
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(1, 1)
    ax0 = fig.add_subplot(gs[0])

    for i in range(0, len(block_lengths)):
        outputs = model_test_track(block_length=block_lengths[i], axle_pos_a=[], axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([0]), y_trac=1.6, y_sig=0.1)
        leak = outputs['yg_sig_a']
        i1[i] = leak[100]

    ax0.plot(block_lengths, i1)
    ax0.set_xlabel('Block length (km)')
    ax0.set_ylabel('Total leakage (S)')

    plt.show()


def block_length():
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
            outputs = model_test_track(block_length=block_lengths[i], axle_pos_a=[], axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([e_fields[j]]), y_trac=1.6, y_sig=0.1)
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


def block_length_thresholds():
    misoperation_e = np.arange(1, 11, 1)
    length_thresholds = np.array([2.94, 1.99, 1.55, 1.28, 1.09, 0.96, 0.85, 0.77, 0.70, 0.64])

    plt.rcParams['font.size'] = '12'
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(1, 1)
    ax0 = fig.add_subplot(gs[0])
    ax0.plot(length_thresholds, misoperation_e, color='red')
    ax0.set_xlim(0.5, 3)
    ax0.set_ylim(0, 11)
    ax0.set_xlabel('Block length (km)')
    ax0.set_ylabel('Right-side failure misoperation E (V/km)')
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


def signal_rail_leakage():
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
            outputs = model_test_track(axle_pos_a=[], axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([e_fields[j]]), y_trac=1.6, y_sig=leakages[i])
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


def signal_rail_leakage_thresholds():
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


def signal_rail_leakage_currents():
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


def traction_rail_leakage_all():
    leakages = np.arange(1, 9, 0.1)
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
            outputs = model_test_track(axle_pos_a=[], axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([e_fields[j]]), y_trac=leakages[i], y_sig=0.1)
            ia = outputs['i_relays_a']
            i1[i] = ia[49]
            i2[i] = ia[50]

        ax0.plot(leakages, i1, label=f'E = {e_fields[j]} V/km')
        ax1.plot(leakages, i2, label=f'E = {e_fields[j]} V/km')

        ax0.legend()
        ax1.legend()

        ax1.set_xlabel('Traction rail parallel admittance (S/km)')
        ax1.set_ylabel('Relay current (A)')

        ax0.axhline(0.055, color='tomato', linestyle='--')
        ax1.axhline(0.055, color='tomato', linestyle='--')
        ax0.axhline(-0.055, color='tomato', linestyle='--')
        ax1.axhline(-0.055, color='tomato', linestyle='--')

    plt.show()


def traction_rail_leakage_two():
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
            outputs = model_test_track(axle_pos_a=[], axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([e_fields[j]]), y_trac_individual=leakages[i], y_trac=1.6, y_sig=0.1)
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


def rail_impedance():
    impedances = np.array([0.0289, 0.035, 0.25])
    impedances = np.arange(0.025, 0.3, 0.025)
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
            outputs = model_test_track(axle_pos_a=[], axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([e_fields[j]]), y_trac=1.6, y_sig=0.1, z_trac=impedances[i], z_sig=impedances[i])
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


def rail_impedance_currents():
    impedances = np.array([0.0289, 0.035, 0.25])
    e_fields = np.arange(6, 10.1, 0.01)

    plt.rcParams['font.size'] = '12'
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(1, 1)
    ax0 = fig.add_subplot(gs[0])

    outputs = model_test_track(axle_pos_a=[], axle_pos_b=[], ex_uniform=np.zeros(len(e_fields)), ey_uniform=e_fields, y_trac=1.6, y_sig=0.1, z_trac=impedances[0], z_sig=impedances[0])
    ia = outputs['i_relays_a']
    outputs = model_test_track(axle_pos_a=[], axle_pos_b=[], ex_uniform=np.zeros(len(e_fields)), ey_uniform=e_fields, y_trac=1.6, y_sig=0.1, z_trac=impedances[1], z_sig=impedances[1])
    ia_weld = outputs['i_relays_a']
    outputs = model_test_track(axle_pos_a=[], axle_pos_b=[], ex_uniform=np.zeros(len(e_fields)), ey_uniform=e_fields, y_trac=1.6, y_sig=0.1, z_trac=impedances[2], z_sig=impedances[2])
    ia_joint = outputs['i_relays_a']

    ax0.plot(e_fields, ia[50, :], label=f'Model value')
    ax0.plot(e_fields, ia_weld[50, :], label=f'Continuous welded rail')
    ax0.plot(e_fields, ia_joint[50, :], label=f'Jointed rail')

    ax0.set_xlabel('Electric field strength (V/km)')
    ax0.set_ylabel('Relay current (A)')

    ax0.legend()

    ax0.axhline(0.055, color='tomato', linestyle='--')
    ax0.axhline(-0.055, color='tomato', linestyle='--')

    ax0.grid(alpha=0.5)

    plt.show()


def orientation():
    outputs = model_test_track(block_bearing=np.array([0]), axle_pos_a=[], axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([10]), y_trac=1.6)
    ia = outputs['i_relays_a']
    i1 = ia[49]
    i2 = ia[50]
    #v = outputs['v_matrix']

    plt.plot(ia, '.')
    #plt.plot(v)

    plt.show()


def orientation_currents():
    plt.rcParams['font.size'] = '12'
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(2, 1)
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])

    e_fields = np.arange(-10, 10.1, 0.1)
    angles = np.array([0, 45, 90, 135, 180, 225, 315])
    for i in range(0, len(angles)):
        outputs = model_test_track(block_bearing=np.array([np.deg2rad(angles[i])]), axle_pos_a=[], axle_pos_b=[], ex_uniform=np.zeros(len(e_fields)), ey_uniform=e_fields, y_trac=1.6)
        ia = outputs['i_relays_a']
        i49 = ia[49, :]
        i50 = ia[50, :]
        ax0.plot(e_fields, i49, label=f'{angles[i]} degrees')
        ax1.plot(e_fields, i50, label=f'{angles[i]} degrees')

    ax0.legend()
    ax1.legend()

    ax0.axhline(0.055, color='tomato', linestyle='--')
    ax0.axhline(-0.055, color='tomato', linestyle='--')
    ax1.axhline(0.055, color='tomato', linestyle='--')
    ax1.axhline(-0.055, color='tomato', linestyle='--')

    plt.show()


def orientation_currents_alt():
    plt.rcParams['font.size'] = '12'
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(3, 4, hspace=0, wspace=0)
    ax0 = fig.add_subplot(gs[0, :-1])
    ax1 = fig.add_subplot(gs[1, :-1])
    ax2 = fig.add_subplot(gs[2, :-1])
    ax3 = fig.add_subplot(gs[0, -1])
    ax4 = fig.add_subplot(gs[1, -1])
    ax5 = fig.add_subplot(gs[2, -1])

    outputs = model_test_track(block_bearing=np.array([np.deg2rad(90)]), axle_pos_a=[], axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([0]), y_trac=1.6)
    ia = outputs['i_relays_a']
    ax0.plot(ia, '.', label='E = 0 V/km')

    outputs = model_test_track(block_bearing=np.array([np.deg2rad(45)]), axle_pos_a=[], axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([0]), y_trac=1.6)
    ia = outputs['i_relays_a']
    ax1.plot(ia, '.', label='E = 0 V/km')

    outputs = model_test_track(block_bearing=np.array([np.deg2rad(0)]), axle_pos_a=[], axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([0]), y_trac=1.6)
    ia = outputs['i_relays_a']
    ax2.plot(ia, '.', label='E = 0 V/km')

    outputs = model_test_track(block_bearing=np.array([np.deg2rad(90)]), axle_pos_a=[], axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([5]), y_trac=1.6)
    ia = outputs['i_relays_a']
    ax0.plot(ia, '.', label='E = 5 V/km')

    outputs = model_test_track(block_bearing=np.array([np.deg2rad(45)]), axle_pos_a=[], axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([5]), y_trac=1.6)
    ia = outputs['i_relays_a']
    ax1.plot(ia, '.', label='E = 5 V/km')

    outputs = model_test_track(block_bearing=np.array([np.deg2rad(0)]), axle_pos_a=[], axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([5]), y_trac=1.6)
    ia = outputs['i_relays_a']
    ax2.plot(ia, '.', label='E = 5 V/km')

    outputs = model_test_track(block_bearing=np.array([np.deg2rad(90)]), axle_pos_a=[], axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([10]), y_trac=1.6)
    ia = outputs['i_relays_a']
    ax0.plot(ia, '.', label='E = 10 V/km')

    outputs = model_test_track(block_bearing=np.array([np.deg2rad(45)]), axle_pos_a=[], axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([10]), y_trac=1.6)
    ia = outputs['i_relays_a']
    ax1.plot(ia, '.', label='E = 10 V/km')

    outputs = model_test_track(block_bearing=np.array([np.deg2rad(0)]), axle_pos_a=[], axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([10]), y_trac=1.6)
    ia = outputs['i_relays_a']
    ax2.plot(ia, '.', label='E = 10 V/km')

    ax3.plot((0, 5, 7, 12), (0, 0, 0, 0), color='black')
    ax4.plot((0, 5.5, 6.5, 12), (0, 0, 1, 1), color='black')
    ax5.plot((0, 6, 6, 12), (0, 0, 1, 1), color='black')

    ax3.set_ylim(-8, 8)
    ax4.set_ylim(-8, 8)
    ax5.set_ylim(-8, 8)

    ax0.tick_params(labelbottom=False, which='both', direction='in')
    ax1.tick_params(labelbottom=False, which='both', direction='in')
    ax2.tick_params(labelbottom=True, which='both', direction='in')
    ax0.sharex(ax2)
    ax1.sharex(ax2)
    ax3.tick_params(labelleft=False, labelbottom=False, which='both', direction='in')
    ax4.tick_params(labelleft=False, labelbottom=False, which='both', direction='in')
    ax5.tick_params(labelleft=False, labelbottom=False, which='both', direction='in')
    ax3.set_xticks([])
    ax4.set_xticks([])
    ax5.set_xticks([])
    ax3.set_yticks([])
    ax4.set_yticks([])
    ax5.set_yticks([])

    ax0.legend(ncols=3, loc='upper center')
    ax1.legend(ncols=3, loc='upper center')
    ax2.legend(ncols=3, loc='upper center')

    ax0.axvline(49.5, color='gray', alpha=0.25, linewidth=1)
    ax1.axvline(49.5, color='gray', alpha=0.25, linewidth=1)
    ax2.axvline(49.5, color='gray', alpha=0.25, linewidth=1)

    ax1.set_ylabel('Relay current (A)')
    ax2.set_xlabel('Track circuit block')

    ax0.set_ylim(-1, 1)
    ax1.set_ylim(-1, 1)
    ax2.set_ylim(-1, 1)

    plt.show()


def signal_rail_leakage_rsws_test():
    leakages = np.array([0.01, 1])
    e_fields = np.array([1])
    i1 = np.empty(len(leakages))
    i2 = np.empty(len(leakages))

    plt.rcParams['font.size'] = '12'
    fig = plt.figure(figsize=(10, 6))
    gs = GridSpec(2, 1)
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])

    axles = np.array([50 * 0.8 - 0.2])
    axles = []

    for j in range(0, len(e_fields)):
        for i in range(0, len(leakages)):
            print()
            print("LEAKAGE:" + str(leakages[i]))
            outputs = model_test_track(axle_pos_a=axles, axle_pos_b=[], ex_uniform=np.array([0]), ey_uniform=np.array([e_fields[j]]), y_trac=1.6, y_sig=leakages[i])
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


#block_length_v_leakage()
#block_length()
#e_field_dir()
#signal_rail_leakage()
#traction_rail_leakage_two()
#rail_impedance()
#rail_impedance_currents()
#block_length_thresholds()
#signal_rail_leakage_thresholds()
#signal_rail_leakage_currents()
#traction_rail_leakage_all()
#orientation()
#orientation_currents()
#orientation_currents_alt()

signal_rail_leakage_rsws_test()
