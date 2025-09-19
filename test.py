# ====================== 1. 加载点云并预处理（沿用原代码） ======================
import open3d as o3d
import numpy as np
from sklearn.cluster import DBSCAN
import random
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares

# 读取STL并采样
mesh = o3d.io.read_triangle_mesh("MV-CS060-10GMGC.stl")
pcd = mesh.sample_points_uniformly(number_of_points=100000)
print(f"采样后点云点数: {len(pcd.points)}")

# 去噪
cl, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
pcd_clean = pcd.select_by_index(ind)
print(f"去噪后点云点数: {len(pcd_clean.points)}")

# 下采样
voxel_size = 0.005
down_pcd = pcd_clean.voxel_down_sample(voxel_size)
o3d.visualization.draw_geometries([down_pcd], window_name="下采样后点云", width=800, height=600)

# ====================== 2. RANSAC提取与Z轴垂直的面（法向量与Z轴平行） ======================
max_planes = 36  # 最多提取36个平面（根据实际调整）
plane_models = []
plane_clouds = []
rest_cloud = down_pcd

for i in range(max_planes):
    if len(rest_cloud.points) < 100:
        break
    # RANSAC分割平面
    plane_model, inliers = rest_cloud.segment_plane(
        distance_threshold=0.002,  # 平面内点的最大距离阈值（根据点云精度调整）
        ransac_n=3,                # 随机采样3点拟合平面
        num_iterations=1000        # RANSAC迭代次数
    )
    [a, b, c, d] = plane_model
    plane = rest_cloud.select_by_index(inliers)
    if len(plane.points) < 600:  # 过滤点数过少的平面（噪声）
        continue
    print(f"第{i+1}个平面模型: {plane_model}, 点数: {len(plane.points)}")
    
    # 估计法向量（用于判断方向）
    plane.estimate_normals()
    plane.paint_uniform_color([random.random(), random.random(), random.random()])
    
    plane_models.append(plane_model)
    plane_clouds.append(plane)
    rest_cloud = rest_cloud.select_by_index(inliers, invert=True)  # 保留剩余点云

# ====================== 3. 筛选与Z轴垂直的面（法向量与Z轴平行） ======================
z_axis = np.array([0, 0, 1])  # Z轴单位向量
parallel_threshold = 0.95     # 法向量与Z轴夹角余弦值阈值（接近1表示平行）
target_plane = None           # 存储最终目标平面（距离原点最近且与Z轴垂直）
target_model = None           # 存储目标平面的方程参数 [a,b,c,d]
target_k = None               # 存储目标平面的Z坐标（k = z值）

for idx, (plane, model) in enumerate(zip(plane_clouds, plane_models)):
    normal = np.array(model[:3])
    normal = normal / np.linalg.norm(normal)  # 单位法向量
    
    # 计算法向量与Z轴的夹角余弦值（越接近1，法向量与Z轴越平行）
    cos_angle = np.abs(np.dot(normal, z_axis))
    
    if cos_angle > parallel_threshold:
        [a, b, c, d] = model
        # 计算平面到原点的距离（公式：|d| / √(a²+b²+c²)）
        distance = np.abs(d) / np.sqrt(a**2 + b**2 + c**2)
        plane_z = -d / c  # 平面的Z坐标（因与Z轴垂直，c≈±1，故k = -d/c）
        
        print(f"面 {idx+1} 与Z轴垂直（法向量Z分量: {normal[2]:.4f}，夹角余弦: {cos_angle:.4f}，Z坐标: {plane_z:.6f}，距离原点: {distance:.6f}）")
        
        # 选择距离原点最近的面作为目标平面
        if target_plane is None or distance < np.abs(-target_model[3]/target_model[2]):
            target_plane = plane
            target_model = model
            target_k = plane_z

if target_plane is None:
    raise ValueError("未找到与Z轴垂直的面，请调整平行度阈值（parallel_threshold）")

print(f"目标平面（距离原点最近）的Z坐标: {target_k:.6f}")

# ====================== 4. 提取目标平面Z轴负向一侧的点云 ======================
# 获取点云的所有点的Z坐标
all_points = np.asarray(down_pcd.points)
z_coords = all_points[:, 2]

# 筛选Z坐标小于目标平面Z坐标的点（Z轴负向一侧）
negative_mask = z_coords < target_k
negative_points = all_points[negative_mask]

# 创建负向点云对象
negative_pcd = o3d.geometry.PointCloud()
negative_pcd.points = o3d.utility.Vector3dVector(negative_points)
negative_pcd.paint_uniform_color([0, 0, 1])  # 蓝色标记负向点

# ====================== 5. 可视化验证 ======================
# 复制目标平面并标记颜色（绿色）
target_plane_copy = target_plane.voxel_down_sample(voxel_size=0.005)  # 避免修改原数据
target_plane_copy.paint_uniform_color([0, 1, 0])  # 绿色

# 添加坐标轴和原点标记
origin_size = 0.1  # 坐标轴长度（根据点云尺度调整）
axis_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=origin_size, origin=[0, 0, 0])

# 可视化结果
o3d.visualization.draw_geometries(
    [target_plane_copy, negative_pcd, axis_frame],
    window_name=f"目标平面（Z={target_k:.6f}）的Z轴负向点云",
    width=1000,
    height=800
)

