"""Reusable workspace plotting for current and future milestones."""
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Patch
from matplotlib.lines import Line2D
import numpy as np


def plot_environment(env, ax=None, path=None, path_label="Candidate path"):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7), constrained_layout=True)
    c = env.config
    for obstacle in env.obstacles:
        center = (obstacle.x, obstacle.y)
        ax.add_patch(Circle(center, obstacle.inflated_radius(c.safety_margin),
                            facecolor="#f6cc91", edgecolor="#bf7b20",
                            linestyle="--", alpha=0.7))
    for obstacle in env.obstacles:
        center = (obstacle.x, obstacle.y)
        ax.add_patch(Circle(center, obstacle.radius, facecolor="#737d89",
                            edgecolor="#414b55"))
    handles = [Patch(facecolor="#737d89", label="Obstacle"),
               Patch(facecolor="#f6cc91", edgecolor="#bf7b20", linestyle="--",
                     label="Safety margin")]
    if env.start is not None:
        ax.scatter(*env.start, color="#16834b", s=90, marker="o", zorder=5)
        handles.append(Line2D([], [], color="#16834b", marker="o", linestyle="none", label="Start"))
    if env.goal is not None:
        ax.scatter(*env.goal, color="#2667ad", s=180, marker="*", zorder=5)
        handles.append(Line2D([], [], color="#2667ad", marker="*", linestyle="none", label="Goal"))
    if path is not None:
        path = np.asarray(path)
        line, = ax.plot(path[:, 0], path[:, 1], color="#243d79", label=path_label)
        handles.append(line)
    ax.set(xlim=(c.x_min, c.x_max), ylim=(c.y_min, c.y_max),
           xlabel="x", ylabel="y", title=f"2D simulation environment | {len(env.obstacles)} obstacle(s)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_axisbelow(True)
    ax.grid(alpha=0.22)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2)
    return ax
