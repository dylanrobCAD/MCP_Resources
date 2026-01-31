import matplotlib.pyplot as plt
import io
import numpy as np
# Explicit import for 3d projection
from mpl_toolkits.mplot3d import Axes3D
from typing import List
from .logic import Container

def render_building(containers: List[Container]) -> bytes:
    """
    Renders a list of containers into a PNG image.
    Returns the image bytes.
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Track limits to center the plot
    all_x = []
    all_y = []
    all_z = []

    for c in containers:
        # bar3d takes (x, y, z, dx, dy, dz)
        # We can add a bit of styling like color and alpha
        ax.bar3d(c.x, c.y, c.z, c.dx, c.dy, c.dz,
                 color=c.color, alpha=0.8, edgecolor='k')

        all_x.extend([c.x, c.x + c.dx])
        all_y.extend([c.y, c.y + c.dy])
        all_z.extend([c.z, c.z + c.dz])

    # Set consistent aspect ratio
    # Matplotlib 3D aspect ratio can be tricky.
    # We find the max range and center everything.
    max_range = np.array([max(all_x)-min(all_x),
                          max(all_y)-min(all_y),
                          max(all_z)-min(all_z)]).max() / 2.0

    mid_x = (max(all_x)+min(all_x)) * 0.5
    mid_y = (max(all_y)+min(all_y)) * 0.5
    mid_z = (max(all_z)+min(all_z)) * 0.5

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    # Cosmetics
    ax.set_xlabel('Length (m)')
    ax.set_ylabel('Width (m)')
    ax.set_zlabel('Height (m)')

    # Optional: Hide axes for a "cleaner" design look
    # ax.set_axis_off()

    # View angle (elevation, azimuth)
    ax.view_init(elev=30, azim=-60)

    # Save to buffer
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    plt.close(fig)

    return buf.getvalue()
