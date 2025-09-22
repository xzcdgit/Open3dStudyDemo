import open3d as o3d
import numpy as np
import random

def create_colored_sphere(radius, color, density=1000):
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    pcd = mesh.sample_points_poisson_disk(number_of_points=density)
    pcd.paint_uniform_color(color)
    return pcd

def execute_standard_icp(source, target, max_correspondence_distance, initial_transformation):
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
        relative_fitness=1e-6,
        relative_rmse=1e-6,
        max_iteration=2000)
    result = o3d.pipelines.registration.registration_icp(
        source, target, max_correspondence_distance, initial_transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(), criteria)
    return result

def estimate_normals(pcd, radius=0.1, max_nn=30):
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))

def execute_colored_icp(source, target, max_correspondence_distance, initial_transformation):
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
        relative_fitness=1e-3,
        relative_rmse=1e-3,
        max_iteration=500)
    result = o3d.pipelines.registration.registration_colored_icp(
        source, target, max_correspondence_distance, initial_transformation,
        o3d.pipelines.registration.TransformationEstimationForColoredICP(),
        criteria)
    return result

# 创建两个绿色的球体
sphere1 = create_colored_sphere(1.0, [1, 0, 0], density=1000)
sphere2 = create_colored_sphere(1.2, [0, 1, 0], density=1500)
sphere3 = create_colored_sphere(1.4, [0, 0, 1], density=2000)

# 对第二个球体进行变换
transformation = np.array([[0.862, 0.011, -0.507, 1.5],
                           [-0.139, 0.967, -0.215, 1.7],
                           [0.487, 0.255, 0.835, -1.4],
                           [0.0, 0.0, 0.0, 1.0]])
sphere2.transform(transformation)

# 对第三个球体进行变换
transformation = np.array([[0.862, 0.011, -0.507, -1.5],
                           [-0.139, 0.967, -0.215, 0.7],
                           [0.487, 0.255, 0.835, -1.4],
                           [0.0, 0.0, 0.0, 1.0]])

sphere3.transform(transformation)


# 估算法线
estimate_normals(sphere1)
estimate_normals(sphere2)
estimate_normals(sphere3)

o3d.visualization.draw_geometries([sphere1, sphere2, sphere3], window_name="Before Registration")


# 使用彩色ICP进行配准
max_correspondence_distance = 5.0  # 增大最大对应点距离
initial_transformation = np.identity(4)
result_standard_icp1 = execute_standard_icp(sphere1, sphere2, max_correspondence_distance, initial_transformation)
result_standard_icp3 = execute_standard_icp(sphere3, sphere2, max_correspondence_distance, initial_transformation)

# 应用变换到第一个球体点云
sphere1.transform(result_standard_icp1.transformation)
sphere3.transform(result_standard_icp3.transformation)

# 可视化配准后的点云
print("配准后的点云：")
o3d.visualization.draw_geometries([sphere1, sphere2, sphere3], window_name="After Registration")

