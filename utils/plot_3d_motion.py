import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.animation import FFMpegWriter

import torch

# Skeleton definition
kinematic_tree = [
    [0, 2, 5, 8, 11],
    [0, 1, 4, 7, 10],
    [0, 3, 6, 9, 12, 15],
    [9, 14, 17, 19, 21],
    [9, 13, 16, 18, 20]
]
colors = [
    'red','blue','black','red','blue',
    'darkblue','darkblue','darkblue','darkblue','darkblue',
    'darkred','darkred','darkred','darkred','darkred'
]
def plot_3d_motion_smplx(save_path, joints, velocities, input_index, title="", figsize=(4,4), fps=30):
    """Animate skeleton joints, bones, root trajectory, and XZ ground plane."""
    
    # print('joints shape:', joints.shape)
    
    if isinstance(joints, torch.Tensor):
        joints = joints.cpu().numpy()
    
    if joints.ndim == 2: # (T, 66)
        joints = joints.reshape(-1, 22, 3)
    assert joints.ndim == 3 and joints.shape[1:] == (22, 3), f"{joints.shape}"
    
    # --- 좌표계 변환: canonical (X-left, Y-up, Z-forward) → plot (X-right, Y-forward, Z-up)
    joints[..., 0] = -joints[..., 0]  # X 반전
    joints[..., 1] = -joints[..., 1]  # Y 반전
    # joints[..., 1], joints[..., 2] = joints[..., 2].copy(), joints[..., 1].copy()  # Y=Z, Z=Y
    
    if velocities is not None:
        if isinstance(velocities, torch.Tensor):
            velocities = velocities.cpu().numpy()
        velocities[..., 0] = -velocities[..., 0]
        velocities[..., 1] = -velocities[..., 1]
        # velocities[..., 1], velocities[..., 2] = velocities[..., 2].copy(), velocities[..., 1].copy()

    
    T = joints.shape[0]
    trajec = joints[:, 0, [0, 1]]  # (T, 2): root joint's (x, z)
    # Axis bounds
    xyz_min = joints.reshape(-1, 3).min(0)
    xyz_max = joints.reshape(-1, 3).max(0)
    pad = 0.001 * (xyz_max - xyz_min)
    
    # xyz_max = xyz_max.cpu().numpy()
    # xyz_min = xyz_min.cpu().numpy()
    # pad          = pad.cpu().numpy()
    
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=20, azim=90)  # Y+ is forward
    # ax.view_init(elev=120, azim=-90)  # Z+ is up, X+ is right
    # ax.view_init(elev=20, azim=-60)
    ax.dist = 5
    def set_axes_equal(ax):
        """Make 3D axes have equal scale."""
        x_limits = ax.get_xlim3d()
        y_limits = ax.get_ylim3d()
        z_limits = ax.get_zlim3d()
        x_range = abs(x_limits[1] - x_limits[0])
        y_range = abs(y_limits[1] - y_limits[0])
        z_range = abs(z_limits[1] - z_limits[0])
        plot_radius = 0.4 * max(x_range, y_range, z_range)
        x_mid = np.mean(x_limits)
        y_mid = np.mean(y_limits)
        z_mid = np.mean(z_limits)
        ax.set_xlim3d(x_mid - plot_radius, x_mid + plot_radius)
        ax.set_ylim3d(y_mid - plot_radius, y_mid + plot_radius)
        ax.set_zlim3d(z_mid - plot_radius, z_mid + plot_radius)
    ax.set_xlim(xyz_min[0] - pad[0], xyz_max[0] + pad[0])
    ax.set_ylim(xyz_min[1] - pad[1], xyz_max[1] + pad[1])
    ax.set_zlim(xyz_min[2] - pad[2], xyz_max[2] + pad[2])
    #
    set_axes_equal(ax)
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1))
    words = title.split(' ')
    if len(words) > 10:
        title = '\n'.join([' '.join(words[:10]), ' '.join(words[10:])])
    ax.set_title(title, pad=8)
    
    arrow_len = (xyz_max - xyz_min).max() * 0.2
    origin = np.array([0, 0, 0])
    
    def draw_axes():
        # X 축 (빨강)
        ax.quiver(origin[0], origin[1], origin[2],
                  arrow_len, 0, 0, color='r', linewidth=2)
        ax.text(origin[0] + arrow_len, origin[1], origin[2], 'X', color='r', fontsize=12)
        # Y 축 (초록)
        ax.quiver(origin[0], origin[1], origin[2],
                  0, arrow_len, 0, color='g', linewidth=2)
        ax.text(origin[0], origin[1] + arrow_len, origin[2], 'Y', color='g', fontsize=12)
        # Z 축 (파랑)
        ax.quiver(origin[0], origin[1], origin[2],
                  0, 0, arrow_len, color='b', linewidth=2)
        ax.text(origin[0], origin[1], origin[2] + arrow_len, 'Z', color='b', fontsize=12)
    
    # ------- Ground plane on XY (at fixed z = ground_z) -------
    def plot_xy_plane(minx, maxx, miny, maxy, z_level):
        verts = [
            [minx, miny, z_level],
            [minx, maxy, z_level],
            [maxx, maxy, z_level],
            [maxx, miny, z_level]
        ]
        plane = Poly3DCollection([verts])
        plane.set_facecolor((0.5, 0.5, 0.5, 0.4))
        plane.set_zorder(0)
        ax.add_collection3d(plane)
    # ground_z = xyz_min[2] - 0.01
    ground_z = 0.0
    plot_xy_plane(xyz_min[0]-pad[0], xyz_max[0]+pad[0],
                  xyz_min[1]-pad[1], xyz_max[1]+pad[1],
                  ground_z)
    
    draw_axes()
    # ----------------------------------------------------------
    dots = ax.scatter([], [], [], s=10, c="black")
    lines = [ax.plot([], [], [], lw=4 if i < 5 else 2, color=colors[i])[0]
             for i in range(len(kinematic_tree))]
    traj = ax.plot([], [], [], lw=1, color='blue')[0]
    
    frame_text = ax.text2D(
        0.02, 0.05,                       # 액자 좌표(좌측 상단)
        "",                               # 초기 빈 문자열
        transform=ax.transAxes,           # 2D 축 좌표 사용
        color="black",
        fontsize=12
    )
    
    
    # 250613
    arrow_collection = [None]
    
    default_dot_color = dots.get_facecolor()[0]  # (4,) RGBA
    default_line_colors = [ln.get_color() for ln in lines]
    
    def init():
        dots._offsets3d = ([], [], [])
        for ln in lines:
            ln.set_data_3d([], [], [])
        traj.set_data_3d([], [], [])
        frame_text.set_text("")
        
        # 250613
        arrow_collection[0] = None
        
        dots.set_color(default_dot_color)
        for ln, c in zip(lines, default_line_colors):
            ln.set_color(c)
        
        return [dots, *lines, traj, frame_text]
    def update(t):
        # --- dots & bones (unchanged) -----------------------
        x, y, z = joints[t,:,0], joints[t,:,1], joints[t,:,2]
        dots._offsets3d = (x, y, z)
        for chain, ln in zip(kinematic_tree, lines):
            ln.set_data_3d(joints[t, chain, 0],
                        joints[t, chain, 1],
                        joints[t, chain, 2])
        # --- world‑based trajectory -------------------------
        if t > 0:
            traj_x = trajec[:t, 0]          #  root X history
            traj_y = trajec[:t, 1]          #  root Y history
            traj_z = np.full_like(traj_x, ground_z)
            traj.set_data_3d(traj_x, traj_y, traj_z)
        # return [dots, *lines, traj]
    
        # 250613
        # color = 'red' if t in input_index else 'black'
        # for ln in lines:
        #     ln.set_color(color)
        # dots.set_color(color)
        
        
        if t in input_index:
            color = 'green'
            dots.set_color(color)
            for ln in lines:
                ln.set_color(color)
        else:
            dots.set_color(default_dot_color)
            for ln, c in zip(lines, default_line_colors):
                ln.set_color(c)
                
        # dots.set_color(default_dot_color)
        # for ln, c in zip(lines, default_line_colors):
        #     ln.set_color(c)
        
        if arrow_collection[0] is not None:
            arrow_collection[0].remove()
            arrow_collection[0] = None
        
        scale_factor = 3
        v = velocities[t] * scale_factor  # (22, 3) 벡터 크기 조정
        
        vel_input_index = [29]
        arrow_color = 'red' if t in vel_input_index else 'black'
        color_array = np.full((v.shape[0],), arrow_color)
        
        arr = ax.quiver(
            x, y, z,             # 시작점
            v[:,0], v[:,1], v[:,2],  # 벡터 방향
            # length=0.1,          # 스케일: 필요에 맞게 조정
            normalize=False,      # 벡터 크기에 따라 길이 자동 조정
            linewidth=1,
            color=color_array
        )
        arrow_collection[0] = arr
        frame_text.set_text(f"Frame {t+1}/{T}")
        return [dots, *lines, traj, *arrow_collection]
        
        # for arr in arrow_collection:
        #     arr.remove()
        # arrow_collection.clear()
        
        # if t in input_index:
            
        #     if len(arrow_collection) > 0:
        #         arrow_collection.pop(0)            
            
        #     v = velocities[t]  # → (22,3)
        #     arr = ax.quiver(
        #         x, y, z,             # 시작점
        #         v[:,0], v[:,1], v[:,2],  # 벡터 방향
        #         length=0.1,          # 스케일: 필요에 맞게 조정
        #         normalize=True,      # 벡터 크기에 따라 길이 자동 조정
        #         linewidth=1
        #     )
        #     arrow_collection.append(arr)

        # return [dots, *lines, traj, *arrow_collection]
    
    ani = FuncAnimation(fig, update, frames=T, init_func=init,
                        interval=1000 / fps, blit=True)
    # ani.save(save_path, writer=PillowWriter(fps=fps))
    ani.save(save_path, writer=FFMpegWriter(fps=fps))
    plt.close(fig)
    
def plot_3d_motion_smplx_for_sanity(save_path, joints, title="", figsize=(4,4), fps=30):
    """Animate skeleton joints, bones, root trajectory, and XZ ground plane."""
    
    # print('joints shape:', joints.shape)
    
    if isinstance(joints, torch.Tensor):
        joints = joints.detach().numpy()
    
    if joints.ndim == 2: # (T, 66)
        joints = joints.reshape(-1, 22, 3)
    assert joints.ndim == 3 and joints.shape[1:] == (22, 3), f"{joints.shape}"
    
    # --- 좌표계 변환: canonical (X-left, Y-up, Z-forward) → plot (X-right, Y-forward, Z-up)
    joints[..., 0] = -joints[..., 0]  # X 반전
    joints[..., 1] = -joints[..., 1]  # Y 반전
    # joints[..., 1], joints[..., 2] = joints[..., 2].copy(), joints[..., 1].copy()  # Y=Z, Z=Y

    
    T = joints.shape[0]
    trajec = joints[:, 0, [0, 1]]  # (T, 2): root joint's (x, z)
    # Axis bounds
    xyz_min = joints.reshape(-1, 3).min(0)
    xyz_max = joints.reshape(-1, 3).max(0)
    pad = 0.001 * (xyz_max - xyz_min)
    
    # xyz_max = xyz_max.cpu().numpy()
    # xyz_min = xyz_min.cpu().numpy()
    # pad          = pad.cpu().numpy()
    
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=20, azim=90)  # Y+ is forward
    # ax.view_init(elev=120, azim=-90)  # Z+ is up, X+ is right
    # ax.view_init(elev=20, azim=-60)
    ax.dist = 5
    def set_axes_equal(ax):
        """Make 3D axes have equal scale."""
        x_limits = ax.get_xlim3d()
        y_limits = ax.get_ylim3d()
        z_limits = ax.get_zlim3d()
        x_range = abs(x_limits[1] - x_limits[0])
        y_range = abs(y_limits[1] - y_limits[0])
        z_range = abs(z_limits[1] - z_limits[0])
        plot_radius = 0.4 * max(x_range, y_range, z_range)
        x_mid = np.mean(x_limits)
        y_mid = np.mean(y_limits)
        z_mid = np.mean(z_limits)
        ax.set_xlim3d(x_mid - plot_radius, x_mid + plot_radius)
        ax.set_ylim3d(y_mid - plot_radius, y_mid + plot_radius)
        ax.set_zlim3d(z_mid - plot_radius, z_mid + plot_radius)
    ax.set_xlim(xyz_min[0] - pad[0], xyz_max[0] + pad[0])
    ax.set_ylim(xyz_min[1] - pad[1], xyz_max[1] + pad[1])
    ax.set_zlim(xyz_min[2] - pad[2], xyz_max[2] + pad[2])
    #
    set_axes_equal(ax)
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1))
    words = title.split(' ')
    if len(words) > 10:
        title = '\n'.join([' '.join(words[:10]), ' '.join(words[10:])])
    ax.set_title(title, pad=8)
    
    arrow_len = (xyz_max - xyz_min).max() * 0.2
    origin = np.array([0, 0, 0])
    
    def draw_axes():
        # X 축 (빨강)
        ax.quiver(origin[0], origin[1], origin[2],
                  arrow_len, 0, 0, color='r', linewidth=2)
        ax.text(origin[0] + arrow_len, origin[1], origin[2], 'X', color='r', fontsize=12)
        # Y 축 (초록)
        ax.quiver(origin[0], origin[1], origin[2],
                  0, arrow_len, 0, color='g', linewidth=2)
        ax.text(origin[0], origin[1] + arrow_len, origin[2], 'Y', color='g', fontsize=12)
        # Z 축 (파랑)
        ax.quiver(origin[0], origin[1], origin[2],
                  0, 0, arrow_len, color='b', linewidth=2)
        ax.text(origin[0], origin[1], origin[2] + arrow_len, 'Z', color='b', fontsize=12)
    
    # ------- Ground plane on XY (at fixed z = ground_z) -------
    def plot_xy_plane(minx, maxx, miny, maxy, z_level):
        verts = [
            [minx, miny, z_level],
            [minx, maxy, z_level],
            [maxx, maxy, z_level],
            [maxx, miny, z_level]
        ]
        plane = Poly3DCollection([verts])
        plane.set_facecolor((0.5, 0.5, 0.5, 0.4))
        plane.set_zorder(0)
        ax.add_collection3d(plane)
    # ground_z = xyz_min[2] - 0.01
    ground_z = 0.0
    plot_xy_plane(xyz_min[0]-pad[0], xyz_max[0]+pad[0],
                  xyz_min[1]-pad[1], xyz_max[1]+pad[1],
                  ground_z)
    
    draw_axes()
    # ----------------------------------------------------------
    dots = ax.scatter([], [], [], s=10, c="black")
    lines = [ax.plot([], [], [], lw=4 if i < 5 else 2, color=colors[i])[0]
             for i in range(len(kinematic_tree))]
    traj = ax.plot([], [], [], lw=1, color='blue')[0]
    
    frame_text = ax.text2D(
        0.02, 0.05,                       # 액자 좌표(좌측 상단)
        "",                               # 초기 빈 문자열
        transform=ax.transAxes,           # 2D 축 좌표 사용
        color="black",
        fontsize=12
    )
    
    

    
    default_dot_color = dots.get_facecolor()[0]  # (4,) RGBA
    default_line_colors = [ln.get_color() for ln in lines]
    
    def init():
        dots._offsets3d = ([], [], [])
        for ln in lines:
            ln.set_data_3d([], [], [])
        traj.set_data_3d([], [], [])
        frame_text.set_text("")
        
        dots.set_color(default_dot_color)
        for ln, c in zip(lines, default_line_colors):
            ln.set_color(c)
        
        return [dots, *lines, traj, frame_text]
    def update(t):
        # --- dots & bones (unchanged) -----------------------
        x, y, z = joints[t,:,0], joints[t,:,1], joints[t,:,2]
        dots._offsets3d = (x, y, z)
        for chain, ln in zip(kinematic_tree, lines):
            ln.set_data_3d(joints[t, chain, 0],
                        joints[t, chain, 1],
                        joints[t, chain, 2])
        # --- world‑based trajectory -------------------------
        if t > 0:
            traj_x = trajec[:t, 0]          #  root X history
            traj_y = trajec[:t, 1]          #  root Y history
            traj_z = np.full_like(traj_x, ground_z)
            traj.set_data_3d(traj_x, traj_y, traj_z)
        
        frame_text.set_text(f"Frame {t+1}/{T}")
        return [dots, *lines, traj]
    
    ani = FuncAnimation(fig, update, frames=T, init_func=init,
                        interval=1000 / fps, blit=True)
    ani.save(save_path, writer=FFMpegWriter(fps=fps))
    plt.close(fig)
    
    
def plot_3d_motion_batch(save_path, joints_batch, velocities_batch, input_index, title="", figsize=(12, 9), fps=30):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, FFMpegWriter
    from mpl_toolkits.mplot3d import Axes3D
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    B, T, J, C = joints_batch.shape
    assert B <= 6, "Grid supports up to 6 motions (3x2)"
    rows, cols = 3, 2

    if isinstance(joints_batch, torch.Tensor):
        joints_batch = joints_batch.cpu().numpy()
    if isinstance(velocities_batch, torch.Tensor):
        velocities_batch = velocities_batch.cpu().numpy()

    # 좌표계 변환 (X, Y 반전)
    joints_batch[..., 0] *= -1
    joints_batch[..., 1] *= -1
    velocities_batch[..., 0] *= -1
    velocities_batch[..., 1] *= -1

    print(f"[DEBUG] joints_batch shape: {joints_batch.shape}")  # (B, T, J, C)
    print(f"[DEBUG] velocities_batch shape: {velocities_batch.shape}")  # (B, T, J, C)

    fig = plt.figure(figsize=figsize)
    axes = []
    action_velocity = ['backflip', 'forwardroll', 'forwardrun', 'leftkick', 'rightkick', 'motion6']

    for i in range(B):
        ax = fig.add_subplot(rows, cols, i + 1, projection='3d')
        ax.view_init(elev=20, azim=90)
        ax.set_axis_off()
        ax.set_title(f"{action_velocity[i]}", fontsize=10)
        axes.append(ax)
        
        ax.scatter([0], [0], [0],
                   color='green',      # 원점 마커 색상
                   s=50,               # 마커 크기
                   depthshade=False)   # 3D shading 끄기 (원점이 잘 보이도록)

    # ----- kinematic tree and colors -----
    kinematic_tree = [
        [0, 2, 5, 8, 11],
        [0, 1, 4, 7, 10],
        [0, 3, 6, 9, 12, 15],
        [9, 14, 17, 19, 21],
        [9, 13, 16, 18, 20]
    ]
    colors = [
        'red','blue','black','red','blue',
        'darkblue','darkblue','darkblue','darkblue','darkblue',
        'darkred','darkred','darkred','darkred','darkred'
    ]

    # elements
    dots_list, lines_list, traj_list = [], [], []
    frame_text_list, arrow_collection_list = [], []
    default_dot_colors, default_line_colors = [], []

    def plot_xy_plane(ax, minx, maxx, miny, maxy, z_level):
        verts = [
            [minx, miny, z_level],
            [minx, maxy, z_level],
            [maxx, maxy, z_level],
            [maxx, miny, z_level]
        ]
        plane = Poly3DCollection([verts])
        plane.set_facecolor((0.5, 0.5, 0.5, 0.4))
        plane.set_zorder(0)
        ax.add_collection3d(plane)

    for i in range(B):
        ax = axes[i]
        joints = joints_batch[i]
        velocities = velocities_batch[i]
        trajec = joints[:, 0, [0, 1]]

        xyz_min = joints.reshape(-1, 3).min(0)
        xyz_max = joints.reshape(-1, 3).max(0)
        pad = 0.001 * (xyz_max - xyz_min)
        ax.set_xlim(xyz_min[0] - pad[0], xyz_max[0] + pad[0])
        ax.set_ylim(xyz_min[1] - pad[1], xyz_max[1] + pad[1])
        ax.set_zlim(xyz_min[2] - pad[2], xyz_max[2] + pad[2])
        ax.set_box_aspect((1, 1, 1))

        # === plot ground plane ===
        ground_z = 0.0
        plot_xy_plane(ax, xyz_min[0]-pad[0], xyz_max[0]+pad[0],
                      xyz_min[1]-pad[1], xyz_max[1]+pad[1],
                      ground_z)

        dots = ax.scatter([], [], [], s=10, c="black")
        lines = [ax.plot([], [], [], lw=4 if k < 5 else 2, color=colors[k])[0] for k in range(len(kinematic_tree))]
        traj = ax.plot([], [], [], lw=1, color='blue')[0]
        txt = ax.text2D(0.02, 0.05, "", transform=ax.transAxes, fontsize=10)
        arrow_collection = [None]

        default_dot_colors.append(dots.get_facecolor()[0])
        default_line_colors.append([ln.get_color() for ln in lines])

        dots_list.append(dots)
        lines_list.append(lines)
        traj_list.append(traj)
        frame_text_list.append(txt)
        arrow_collection_list.append(arrow_collection)

    def init():
        for i in range(B):
            dots_list[i]._offsets3d = ([], [], [])
            for ln in lines_list[i]:
                ln.set_data_3d([], [], [])
            traj_list[i].set_data_3d([], [], [])
            frame_text_list[i].set_text("")
            arrow_collection_list[i][0] = None
        return sum([[dots_list[i], *lines_list[i], traj_list[i], frame_text_list[i]] for i in range(B)], [])

    def update(t):
        for i in range(B):
            joints = joints_batch[i]
            velocities = velocities_batch[i]
            trajec = joints[:, 0, [0, 1]]

            x, y, z = joints[t,:,0], joints[t,:,1], joints[t,:,2]
            dots_list[i]._offsets3d = (x, y, z)
            for chain, ln in zip(kinematic_tree, lines_list[i]):
                ln.set_data_3d(joints[t, chain, 0],
                               joints[t, chain, 1],
                               joints[t, chain, 2])
            if t > 0:
                tx = trajec[:t, 0]
                ty = trajec[:t, 1]
                tz = np.zeros_like(tx)
                traj_list[i].set_data_3d(tx, ty, tz)

            if t in input_index:
                color = 'green'
                dots_list[i].set_color(color)
                for ln in lines_list[i]:
                    ln.set_color(color)
            else:
                dots_list[i].set_color(default_dot_colors[i])
                for ln, c in zip(lines_list[i], default_line_colors[i]):
                    ln.set_color(c)

            if arrow_collection_list[i][0] is not None:
                arrow_collection_list[i][0].remove()
                arrow_collection_list[i][0] = None

            v = velocities[t] * 3
            # print(f"[DEBUG] v : {v.shape}, {v}")
            arrow_color = 'red' if t in input_index else 'black'
            color_array = np.full((v.shape[0],), arrow_color)

            arr = axes[i].quiver(
                x, y, z,
                v[:, 0], v[:, 1], v[:, 2],
                normalize=False,
                linewidth=1,
                color=color_array
            )
            arrow_collection_list[i][0] = arr
            frame_text_list[i].set_text(f"Frame {t+1}/{T}")

        return sum([[dots_list[i], *lines_list[i], traj_list[i], frame_text_list[i], arrow_collection_list[i][0]]
                    for i in range(B)], [])

    ani = FuncAnimation(fig, update, frames=T, init_func=init, interval=1000 / fps, blit=True)
    ani.save(save_path, writer=FFMpegWriter(fps=fps))
    plt.close(fig)
    
    
def plot_3d_motion_sample_1(save_path, joints_batch, velocities_batch, input_index, title="", figsize=(12, 9), fps=30):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, FFMpegWriter
    from mpl_toolkits.mplot3d import Axes3D
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    B, T, J, C = joints_batch.shape
    assert B <= 6, "Grid supports up to 6 motions (3x2)"
    rows, cols = 3, 2

    if isinstance(joints_batch, torch.Tensor):
        joints_batch = joints_batch.cpu().numpy()
    if isinstance(velocities_batch, torch.Tensor):
        velocities_batch = velocities_batch.cpu().numpy()

    # 좌표계 변환 (X, Y 반전)
    joints_batch[..., 0] *= -1
    joints_batch[..., 1] *= -1
    velocities_batch[..., 0] *= -1
    velocities_batch[..., 1] *= -1

    print(f"[DEBUG] joints_batch shape: {joints_batch.shape}")  # (B, T, J, C)
    print(f"[DEBUG] velocities_batch shape: {velocities_batch.shape}")  # (B, T, J, C)

    fig = plt.figure(figsize=figsize)
    axes = []
    action_velocity = ['backflip', 'forwardroll', 'forwardrun', 'leftkick', 'rightkick', 'motion6']

    for i in range(B):
        ax = fig.add_subplot(rows, cols, i + 1, projection='3d')
        ax.view_init(elev=20, azim=90)
        ax.set_axis_off()
        ax.set_title(f"{action_velocity[i]}", fontsize=10)
        axes.append(ax)
        
        ax.scatter([0], [0], [0],
                   color='green',      # 원점 마커 색상
                   s=50,               # 마커 크기
                   depthshade=False)   # 3D shading 끄기 (원점이 잘 보이도록)

    # ----- kinematic tree and colors -----
    kinematic_tree = [
        [0, 2, 5, 8, 11],
        [0, 1, 4, 7, 10],
        [0, 3, 6, 9, 12, 15],
        [9, 14, 17, 19, 21],
        [9, 13, 16, 18, 20]
    ]
    colors = [
        'red','blue','black','red','blue',
        'darkblue','darkblue','darkblue','darkblue','darkblue',
        'darkred','darkred','darkred','darkred','darkred'
    ]

    # elements
    dots_list, lines_list, traj_list = [], [], []
    frame_text_list, arrow_collection_list = [], []
    default_dot_colors, default_line_colors = [], []

    def plot_xy_plane(ax, minx, maxx, miny, maxy, z_level):
        verts = [
            [minx, miny, z_level],
            [minx, maxy, z_level],
            [maxx, maxy, z_level],
            [maxx, miny, z_level]
        ]
        plane = Poly3DCollection([verts])
        plane.set_facecolor((0.5, 0.5, 0.5, 0.4))
        plane.set_zorder(0)
        ax.add_collection3d(plane)

    for i in range(B):
        ax = axes[i]
        joints = joints_batch[i]
        velocities = velocities_batch[i]
        trajec = joints[:, 0, [0, 1]]

        xyz_min = joints.reshape(-1, 3).min(0)
        xyz_max = joints.reshape(-1, 3).max(0)
        pad = 0.001 * (xyz_max - xyz_min)
        ax.set_xlim(xyz_min[0] - pad[0], xyz_max[0] + pad[0])
        ax.set_ylim(xyz_min[1] - pad[1], xyz_max[1] + pad[1])
        ax.set_zlim(xyz_min[2] - pad[2], xyz_max[2] + pad[2])
        ax.set_box_aspect((1, 1, 1))

        # === plot ground plane ===
        ground_z = 0.0
        plot_xy_plane(ax, xyz_min[0]-pad[0], xyz_max[0]+pad[0],
                      xyz_min[1]-pad[1], xyz_max[1]+pad[1],
                      ground_z)

        dots = ax.scatter([], [], [], s=10, c="black")
        lines = [ax.plot([], [], [], lw=4 if k < 5 else 2, color=colors[k])[0] for k in range(len(kinematic_tree))]
        traj = ax.plot([], [], [], lw=1, color='blue')[0]
        txt = ax.text2D(0.02, 0.05, "", transform=ax.transAxes, fontsize=10)
        arrow_collection = [None]

        default_dot_colors.append(dots.get_facecolor()[0])
        default_line_colors.append([ln.get_color() for ln in lines])

        dots_list.append(dots)
        lines_list.append(lines)
        traj_list.append(traj)
        frame_text_list.append(txt)
        arrow_collection_list.append(arrow_collection)

    def init():
        for i in range(B):
            dots_list[i]._offsets3d = ([], [], [])
            for ln in lines_list[i]:
                ln.set_data_3d([], [], [])
            traj_list[i].set_data_3d([], [], [])
            frame_text_list[i].set_text("")
            arrow_collection_list[i][0] = None
        return sum([[dots_list[i], *lines_list[i], traj_list[i], frame_text_list[i]] for i in range(B)], [])

    def update(t):
        for i in range(B):
            joints = joints_batch[i]
            velocities = velocities_batch[i]
            trajec = joints[:, 0, [0, 1]]

            x, y, z = joints[t,:,0], joints[t,:,1], joints[t,:,2]
            dots_list[i]._offsets3d = (x, y, z)
            for chain, ln in zip(kinematic_tree, lines_list[i]):
                ln.set_data_3d(joints[t, chain, 0],
                               joints[t, chain, 1],
                               joints[t, chain, 2])
            if t > 0:
                tx = trajec[:t, 0]
                ty = trajec[:t, 1]
                tz = np.zeros_like(tx)
                traj_list[i].set_data_3d(tx, ty, tz)

            if t in input_index:
                color = 'green'
                dots_list[i].set_color(color)
                for ln in lines_list[i]:
                    ln.set_color(color)
            else:
                dots_list[i].set_color(default_dot_colors[i])
                for ln, c in zip(lines_list[i], default_line_colors[i]):
                    ln.set_color(c)

            if arrow_collection_list[i][0] is not None:
                arrow_collection_list[i][0].remove()
                arrow_collection_list[i][0] = None

            v = velocities[t] * 3
            # print(f"[DEBUG] v : {v.shape}, {v}")
            arrow_color = 'red' if t in input_index else 'black'
            color_array = np.full((v.shape[0],), arrow_color)

            arr = axes[i].quiver(
                x, y, z,
                v[:, 0], v[:, 1], v[:, 2],
                normalize=False,
                linewidth=1,
                color=color_array
            )
            arrow_collection_list[i][0] = arr
            frame_text_list[i].set_text(f"Frame {t+1}/{T}")

        return sum([[dots_list[i], *lines_list[i], traj_list[i], frame_text_list[i], arrow_collection_list[i][0]]
                    for i in range(B)], [])

    ani = FuncAnimation(fig, update, frames=T, init_func=init, interval=1000 / fps, blit=True)
    ani.save(save_path, writer=FFMpegWriter(fps=fps))
    plt.close(fig)

    
    

def plot_3d_motion_batch_333(save_path, joints_batch, velocities_batch, input_index, title="", figsize=(12, 15), fps=30):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, FFMpegWriter
    from mpl_toolkits.mplot3d import Axes3D
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    B, T, J, C = joints_batch.shape
    assert B <= 15, "Grid supports up to 15 motions (5x3)"
    rows, cols = 5, 3

    if isinstance(joints_batch, torch.Tensor):
        joints_batch = joints_batch.cpu().numpy()
    if isinstance(velocities_batch, torch.Tensor):
        velocities_batch = velocities_batch.cpu().numpy()

    joints_batch[..., 0] *= -1
    joints_batch[..., 1] *= -1
    velocities_batch[..., 0] *= -1
    velocities_batch[..., 1] *= -1

    fig = plt.figure(figsize=figsize)
    axes = []
    default_names = [f"motion{i}" for i in range(B)]

    for i in range(B):
        ax = fig.add_subplot(rows, cols, i + 1, projection='3d')
        ax.view_init(elev=20, azim=90)
        ax.set_axis_off()
        ax.set_title(default_names[i], fontsize=10)
        axes.append(ax)

    kinematic_tree = [
        [0, 2, 5, 8, 11],
        [0, 1, 4, 7, 10],
        [0, 3, 6, 9, 12, 15],
        [9, 14, 17, 19, 21],
        [9, 13, 16, 18, 20]
    ]
    colors = [
        'red','blue','black','red','blue',
        'darkblue','darkblue','darkblue','darkblue','darkblue',
        'darkred','darkred','darkred','darkred','darkred'
    ]

    dots_list, lines_list, traj_list = [], [], []
    frame_text_list, arrow_collection_list = [], []
    default_dot_colors, default_line_colors = [], []

    def plot_xy_plane(ax, minx, maxx, miny, maxy, z_level):
        verts = [
            [minx, miny, z_level],
            [minx, maxy, z_level],
            [maxx, maxy, z_level],
            [maxx, miny, z_level]
        ]
        plane = Poly3DCollection([verts])
        plane.set_facecolor((0.5, 0.5, 0.5, 0.4))
        plane.set_zorder(0)
        ax.add_collection3d(plane)

    for i in range(B):
        ax = axes[i]
        joints = joints_batch[i]
        velocities = velocities_batch[i]
        trajec = joints[:, 0, [0, 1]]

        xyz_min = joints.reshape(-1, 3).min(0)
        xyz_max = joints.reshape(-1, 3).max(0)
        pad = 0.001 * (xyz_max - xyz_min)
        ax.set_xlim(xyz_min[0] - pad[0], xyz_max[0] + pad[0])
        ax.set_ylim(xyz_min[1] - pad[1], xyz_max[1] + pad[1])
        ax.set_zlim(xyz_min[2] - pad[2], xyz_max[2] + pad[2])
        ax.set_box_aspect((1, 1, 1))

        ground_z = 0.0
        plot_xy_plane(ax, xyz_min[0]-pad[0], xyz_max[0]+pad[0],
                      xyz_min[1]-pad[1], xyz_max[1]+pad[1], ground_z)

        dots = ax.scatter([], [], [], s=10, c="black")
        lines = [ax.plot([], [], [], lw=4 if k < 5 else 2, color=colors[k])[0] for k in range(len(kinematic_tree))]
        traj = ax.plot([], [], [], lw=1, color='blue')[0]
        txt = ax.text2D(0.02, 0.05, "", transform=ax.transAxes, fontsize=10)
        arrow_collection = [None]

        default_dot_colors.append(dots.get_facecolor()[0])
        default_line_colors.append([ln.get_color() for ln in lines])

        dots_list.append(dots)
        lines_list.append(lines)
        traj_list.append(traj)
        frame_text_list.append(txt)
        arrow_collection_list.append(arrow_collection)

    def init():
        for i in range(B):
            dots_list[i]._offsets3d = ([], [], [])
            for ln in lines_list[i]:
                ln.set_data_3d([], [], [])
            traj_list[i].set_data_3d([], [], [])
            frame_text_list[i].set_text("")
            arrow_collection_list[i][0] = None
        return sum([[dots_list[i], *lines_list[i], traj_list[i], frame_text_list[i]] for i in range(B)], [])

    def update(t):
        for i in range(B):
            joints = joints_batch[i]
            velocities = velocities_batch[i]
            trajec = joints[:, 0, [0, 1]]

            x, y, z = joints[t,:,0], joints[t,:,1], joints[t,:,2]
            dots_list[i]._offsets3d = (x, y, z)
            for chain, ln in zip(kinematic_tree, lines_list[i]):
                ln.set_data_3d(joints[t, chain, 0],
                               joints[t, chain, 1],
                               joints[t, chain, 2])
            if t > 0:
                tx = trajec[:t, 0]
                ty = trajec[:t, 1]
                tz = np.zeros_like(tx)
                traj_list[i].set_data_3d(tx, ty, tz)

            if t in input_index:
                color = 'green'
                dots_list[i].set_color(color)
                for ln in lines_list[i]:
                    ln.set_color(color)
            else:
                dots_list[i].set_color(default_dot_colors[i])
                for ln, c in zip(lines_list[i], default_line_colors[i]):
                    ln.set_color(c)

            if arrow_collection_list[i][0] is not None:
                arrow_collection_list[i][0].remove()
                arrow_collection_list[i][0] = None

            v = velocities[t] * 3
            arrow_color = 'red' if t in input_index else 'black'
            color_array = np.full((v.shape[0],), arrow_color)

            arr = axes[i].quiver(
                x, y, z,
                v[:, 0], v[:, 1], v[:, 2],
                normalize=False,
                linewidth=1,
                color=color_array
            )
            arrow_collection_list[i][0] = arr
            frame_text_list[i].set_text(f"Frame {t+1}/{T}")

        return sum([[dots_list[i], *lines_list[i], traj_list[i], frame_text_list[i], arrow_collection_list[i][0]]
                    for i in range(B)], [])

    ani = FuncAnimation(fig, update, frames=T, init_func=init, interval=1000 / fps, blit=True)
    ani.save(save_path, writer=FFMpegWriter(fps=fps))
    plt.close(fig)
