"""Standalone reach animation runner.

This script loads a processed MATLAB file, converts the nested MATLAB fields into
NumPy-friendly containers, and provides reusable animation helpers for:

- a single reach trajectory
- a sequence of reaches with target boxes and markers

It can save animations to GIF or MP4 so they can be viewed outside the notebook.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Rectangle
import numpy as np
from IPython.display import HTML
from scipy.io import loadmat


def _writer_from_path(save_path: str, fps: int):
    if save_path.lower().endswith('.gif'):
        return animation.PillowWriter(fps=fps)
    return animation.FFMpegWriter(fps=fps, bitrate=1800)


def matlab_field_to_python(value):
    arr = np.asarray(value)

    if arr.dtype != object:
        return np.squeeze(arr)

    items = arr.flatten()
    converted = []
    all_scalar_like = True

    for item in items:
        item_arr = np.asarray(item)
        item_sq = np.squeeze(item_arr)
        converted.append(item_sq)

        is_scalar_like = np.isscalar(item_sq) or (
            isinstance(item_sq, np.ndarray) and item_sq.ndim == 0
        )
        if not is_scalar_like:
            all_scalar_like = False

    if all_scalar_like:
        return np.array([np.asarray(v).item() for v in converted])

    out = np.empty(len(converted), dtype=object)
    for i, v in enumerate(converted):
        out[i] = v
    return out


def load_processed_data(mat_path: str):
    data = loadmat(mat_path)
    mat_struct = data['Data'][0, 0]
    field_names = list(mat_struct.dtype.names)
    data_dict = {name: mat_struct[name] for name in field_names}
    return {name: matlab_field_to_python(data_dict[name]) for name in field_names}


def _extract_trial_kinematics(kinematics, reach: int):
    trial = np.asarray(kinematics[reach])
    x = trial[:, 0].astype(float)
    y = trial[:, 1].astype(float)
    t = trial[:, 6].astype(float)
    return trial, x, y, t


def animate_reach_cursor(
    kinematics,
    reach,
    reach_num=None,
    trial_num=None,
    tail=25,
    speedup=1.0,
    save_path=None,
    dpi=120,
):
    _, x, y, t = _extract_trial_kinematics(kinematics, reach)

    if len(t) > 1:
        dt = float(np.median(np.diff(t)))
        interval_ms = max(20, int(round((1000.0 * dt) / max(speedup, 1e-9))))
    else:
        interval_ms = 50

    reach_label = int(np.asarray(reach_num).flatten()[reach]) if reach_num is not None else (reach + 1)
    trial_label = int(np.asarray(trial_num).flatten()[reach]) if trial_num is not None else '?'

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(x, y, color='0.85', lw=1.5, label='Full path')

    cursor, = ax.plot([], [], 'o', color='black', ms=8, label='Cursor')
    trail_line, = ax.plot([], [], '-', color='tab:blue', lw=2, alpha=0.85, label='Recent path')

    ax.set_title(f'Animated Reach {reach_label} | Trial {trial_label}')
    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    ax.grid(True)
    ax.axis('equal')
    ax.legend(loc='best')

    time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, va='top')

    def init():
        cursor.set_data([], [])
        trail_line.set_data([], [])
        time_text.set_text('')
        return cursor, trail_line, time_text

    def update(frame):
        cursor.set_data([x[frame]], [y[frame]])
        start = max(0, frame - tail)
        trail_line.set_data(x[start:frame + 1], y[start:frame + 1])
        time_text.set_text(f't = {t[frame] - t[0]:.3f} s')
        return cursor, trail_line, time_text

    anim = animation.FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=len(x),
        interval=interval_ms,
        blit=True,
        repeat=False,
    )

    if save_path is not None:
        fps = max(1, int(round(1000.0 / interval_ms)))
        anim.save(save_path, writer=_writer_from_path(save_path, fps=fps), dpi=dpi)
        print(f'Saved animation to {save_path}')

    plt.close(fig)
    return HTML(anim.to_jshtml())


def _concatenate_reaches(kinematics, reaches, inter_reach_pause=0.12):
    x_all = []
    y_all = []
    t_all = []
    reach_marks = []

    t_offset = 0.0
    n_so_far = 0
    for r in reaches:
        _, x, y, t = _extract_trial_kinematics(kinematics, r)

        if len(t) == 0:
            continue

        t_rel = t - t[0]
        t_seq = t_rel + t_offset

        x_all.append(x)
        y_all.append(y)
        t_all.append(t_seq)

        n_so_far += len(x)
        reach_marks.append(n_so_far - 1)
        t_offset = t_seq[-1] + inter_reach_pause

    if len(x_all) == 0:
        raise ValueError('No valid reaches found to animate.')

    x_cat = np.concatenate(x_all)
    y_cat = np.concatenate(y_all)
    t_cat = np.concatenate(t_all)
    return x_cat, y_cat, t_cat, reach_marks


def animate_reach_sequence(
    kinematics,
    reaches,
    reach_num=None,
    trial_num=None,
    tail=30,
    speedup=1.0,
    inter_reach_pause=0.12,
    hold_box_size=2.0,
    target_marker_size=8,
    frame_step=1,
    save_path=None,
    dpi=120,
):
    x, y, t, reach_marks = _concatenate_reaches(
        kinematics,
        reaches,
        inter_reach_pause=inter_reach_pause,
    )

    dt_candidates = np.diff(t)
    dt_candidates = dt_candidates[dt_candidates > 0]
    dt = float(np.median(dt_candidates)) if len(dt_candidates) > 0 else 0.01
    interval_ms = max(20, int(round((1000.0 * dt) / max(speedup, 1e-9))))

    frame_step = max(1, int(frame_step))
    frame_indices = np.arange(0, len(x), frame_step)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(x, y, color='0.9', lw=1.4, label='Full sequence path')

    cursor, = ax.plot([], [], 'o', color='black', ms=8, label='Cursor')
    trail_line, = ax.plot([], [], '-', color='tab:green', lw=2, alpha=0.9, label='Recent path')

    for i, mark in enumerate(reach_marks):
        label = 'Targets' if i == 0 else None
        ax.plot(x[mark], y[mark], 'o', color='red', ms=target_marker_size, alpha=0.95, label=label)
        half = hold_box_size / 2.0
        rect = Rectangle(
            (x[mark] - half, y[mark] - half),
            hold_box_size,
            hold_box_size,
            fill=False,
            edgecolor='black',
            linewidth=1.8,
            alpha=0.95,
        )
        ax.add_patch(rect)

    if reach_num is not None:
        labels = [int(np.asarray(reach_num).flatten()[r]) for r in reaches]
        title_left = f'Reach IDs: {labels}'
    else:
        labels = [r + 1 for r in reaches]
        title_left = f'Reach indices: {labels}'

    if trial_num is not None and len(reaches) > 0:
        trial_label = int(np.asarray(trial_num).flatten()[reaches[0]])
        title = f'Animated Reach Sequence | Trial {trial_label} | {title_left}'
    else:
        title = f'Animated Reach Sequence | {title_left}'

    ax.set_title(title)
    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    ax.grid(True)
    ax.axis('equal')
    ax.legend(loc='best')

    time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, va='top')

    def init():
        cursor.set_data([], [])
        trail_line.set_data([], [])
        time_text.set_text('')
        return cursor, trail_line, time_text

    def update(frame):
        idx = frame_indices[frame]
        cursor.set_data([x[idx]], [y[idx]])
        start = max(0, idx - tail)
        trail_line.set_data(x[start:idx + 1], y[start:idx + 1])
        time_text.set_text(f'sequence t = {t[idx] - t[0]:.3f} s')
        return cursor, trail_line, time_text

    anim = animation.FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=len(frame_indices),
        interval=interval_ms,
        blit=True,
        repeat=False,
    )

    if save_path is not None:
        fps = max(1, int(round(1000.0 / interval_ms)))
        anim.save(save_path, writer=_writer_from_path(save_path, fps=fps), dpi=dpi)
        print(f'Saved animation to {save_path}')

    plt.close(fig)
    return HTML(anim.to_jshtml())


def parse_args():
    parser = argparse.ArgumentParser(description='Animate reach trajectories from a processed MATLAB file.')
    parser.add_argument('--mat-file', required=True, help='Path to the processed .mat file.')
    parser.add_argument('--output', default=None, help='Optional output file path (.gif or .mp4).')
    parser.add_argument('--mode', choices=['single', 'sequence'], default='sequence')
    parser.add_argument('--reach', type=int, default=0, help='Reach index for single mode.')
    parser.add_argument('--reaches', type=str, default='0,1,2,3', help='Comma-separated reach indices for sequence mode.')
    parser.add_argument('--speedup', type=float, default=1.0, help='Playback speed factor. Values < 1 are slower.')
    parser.add_argument('--frame-step', type=int, default=1, help='Use every Nth frame for sequence mode.')
    parser.add_argument('--tail', type=int, default=30)
    parser.add_argument('--hold-box-size', type=float, default=2.0)
    parser.add_argument('--target-marker-size', type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    data = load_processed_data(args.mat_file)

    if args.mode == 'single':
        display_obj = animate_reach_cursor(
            data['kinematics'],
            reach=args.reach,
            reach_num=data.get('reach_num'),
            trial_num=data.get('trial_num'),
            tail=args.tail,
            speedup=args.speedup,
            save_path=args.output,
        )
    else:
        reaches = [int(value.strip()) for value in args.reaches.split(',') if value.strip()]
        display_obj = animate_reach_sequence(
            data['kinematics'],
            reaches=reaches,
            reach_num=data.get('reach_num'),
            trial_num=data.get('trial_num'),
            tail=args.tail,
            speedup=args.speedup,
            hold_box_size=args.hold_box_size,
            target_marker_size=args.target_marker_size,
            frame_step=args.frame_step,
            save_path=args.output,
        )

    if args.output is None:
        print('No output file was requested. The animation object was created in-memory.')
    return display_obj


if __name__ == '__main__':
    main()