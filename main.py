# ====================== 1. 加载点云并预处理（沿用原代码） ======================
import open3d as o3d
import numpy as np
from sklearn.cluster import DBSCAN
import random
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares


def mul_plane(pcd, max_planes: int = 10, min_points: int = 500):
    """
    使用RANSAC算法从点云中提取多个平面

    Args:
        - pcd (open3d.geometry.PointCloud): 输入的点云对象
        - max_planes (int): 最大提取平面数量，默认为10

    Returns:
        tuple: (plane_clouds, plane_models, rest_cloud)
            - plane_clouds: 提取到的平面点云列表
            - plane_models: 提取到的平面模型参数列表
            - rest_cloud: 剩余未被分类为平面的点云
    """
    # 存储平面模型参数(ax+by+cz+d=0)的列表
    plane_models = []
    # 存储每个平面点云的列表
    plane_clouds = []
    # 剩余点云，初始为下采样后的完整点云
    rest_cloud = pcd

    # 迭代提取平面，最多提取max_planes个
    for i in range(max_planes):
        # 如果剩余点数少于100，则停止提取
        if len(rest_cloud.points) < 100:
            break

        # 使用RANSAC算法分割平面
        plane_model, inliers = rest_cloud.segment_plane(
            distance_threshold=0.002,  # 平面内点的最大距离阈值（根据点云精度调整）
            ransac_n=3,                # 随机采样3点拟合平面
            num_iterations=1000        # RANSAC迭代次数
        )

        # 提取平面模型参数 a, b, c, d (ax+by+cz+d=0)
        [a, b, c, d] = plane_model

        # 根据内点索引提取平面点云
        plane = rest_cloud.select_by_index(inliers)

        # 过滤点数过少的平面（可能是噪声），如果点数小于600则跳过
        if len(plane.points) < min_points:
            continue

        # 打印当前平面的信息
        # print(f"第{i+1}个平面模型: {plane_model}, 点数: {len(plane.points)}")

        # 估计法向量（用于判断方向）
        plane.estimate_normals()
        # 为平面点云设置随机颜色以便可视化
        plane.paint_uniform_color(
            [random.random(), random.random(), random.random()])

        # 将当前平面模型和点云分别添加到列表中
        plane_models.append(plane_model)
        plane_clouds.append(plane)

        # 从剩余点云中移除当前平面的点，为下一次迭代准备
        rest_cloud = rest_cloud.select_by_index(inliers, invert=True)  # 保留剩余点云

    # 返回提取的平面点云列表、模型参数和剩余点云
    return plane_clouds, plane_models, rest_cloud


def segment_point_cloud_by_y(pcd, num_segments=4):
    """
    沿Y轴将点云分割为指定数量的段
    """
    points = np.asarray(pcd.points)
    y_coords = points[:, 1]  # Y坐标

    # 计算Y轴的范围
    y_min, y_max = np.min(y_coords), np.max(y_coords)
    segment_width = (y_max - y_min) / num_segments

    segments = []
    for i in range(num_segments):
        y_start = y_min + i * segment_width
        y_end = y_min + (i + 1) * segment_width

        # 选择Y坐标在当前段范围内的点
        mask = (y_coords >= y_start) & (y_coords <= y_end)
        segment_points = points[mask]

        # 创建新的点云对象
        segment_pcd = o3d.geometry.PointCloud()
        segment_pcd.points = o3d.utility.Vector3dVector(segment_points)
        segment_pcd.estimate_normals()
        segment_pcd.paint_uniform_color(
            [random.random(), random.random(), random.random()])
        segments.append(segment_pcd)

    return segments


def compute_plane_intersection_line(plane1_model, plane2_model):
    """
    计算两个平面的交线

    参数:
    plane1_model: 第一个平面的模型参数 [a, b, c, d] 表示 ax + by + cz + d = 0
    plane2_model: 第二个平面的模型参数 [a, b, c, d] 表示 ax + by + cz + d = 0

    返回:
    direction: 交线的方向向量
    point: 交线上的一个点
    """
    # 提取平面参数
    a1, b1, c1, d1 = plane1_model
    a2, b2, c2, d2 = plane2_model

    # 计算交线的方向向量（两个平面法向量的叉积）
    normal1 = np.array([a1, b1, c1])
    normal2 = np.array([a2, b2, c2])
    direction = np.cross(normal1, normal2)

    # 检查方向向量是否为零向量（平行平面）
    if np.linalg.norm(direction) < 1e-6:
        return None, None  # 平面平行或重合

    # 归一化方向向量
    direction = direction / np.linalg.norm(direction)

    # 求解交线上的一点，通过解方程组
    # 我们在三个坐标平面中选择一个来求解
    # 选择法向量分量最大的坐标作为自由变量
    abs_c1, abs_c2 = abs(c1), abs(c2)
    abs_b1, abs_b2 = abs(b1), abs(b2)
    abs_a1, abs_a2 = abs(a1), abs(a2)

    # 选择合适的坐标平面以避免数值不稳定
    if abs_c1 + abs_c2 > abs_b1 + abs_b2 and abs_c1 + abs_c2 > abs_a1 + abs_a2:
        # 使用xy平面，设z=0
        # a1*x + b1*y + d1 = 0
        # a2*x + b2*y + d2 = 0
        A = np.array([[a1, b1], [a2, b2]])
        B = np.array([-d1, -d2])
    elif abs_b1 + abs_b2 > abs_a1 + abs_a2:
        # 使用xz平面，设y=0
        # a1*x + c1*z + d1 = 0
        # a2*x + c2*z + d2 = 0
        A = np.array([[a1, c1], [a2, c2]])
        B = np.array([-d1, -d2])
    else:
        # 使用yz平面，设x=0
        # b1*y + c1*z + d1 = 0
        # b2*y + c2*z + d2 = 0
        A = np.array([[b1, c1], [b2, c2]])
        B = np.array([-d1, -d2])

    try:
        # 解二元线性方程组
        solution = np.linalg.solve(A, B)

        # 根据使用的坐标平面构造点
        if abs_c1 + abs_c2 > abs_b1 + abs_b2 and abs_c1 + abs_c2 > abs_a1 + abs_a2:
            # xy平面解
            point = np.array([solution[0], solution[1], 0])
        elif abs_b1 + abs_b2 > abs_a1 + abs_a2:
            # xz平面解
            point = np.array([solution[0], 0, solution[1]])
        else:
            # yz平面解
            point = np.array([0, solution[0], solution[1]])

        return direction, point
    except np.linalg.LinAlgError:
        # 矩阵奇异，无法求解
        return None, None


def remove_close_points(points, min_distance=0.1):
    """
    删除过近的点
    """
    if len(points) <= 1:
        return points
    
    # 计算点之间的距离矩阵
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    
    # 标记需要保留的点
    keep = np.ones(len(points), dtype=bool)
    
    # 对于每个点，如果它与之前保留的点距离过近，则删除它
    for i in range(1, len(points)):
        if np.any(distances[i, :i] < min_distance):
            keep[i] = False
    
    return points[keep]


def find_line_endpoints_on_planes(line_direction, line_point, plane1_points, plane2_points):
    """
    找到交线与两个平面点云的交点作为端点，优先考虑Y轴方向

    参数:
    line_direction: 交线方向向量
    line_point: 交线上的一个点
    plane1_points: 第一个平面的点云
    plane2_points: 第二个平面的点云

    返回:
    start_point: 交线起点
    end_point: 交线终点
    """
    # 归一化方向向量
    line_direction = line_direction / np.linalg.norm(line_direction)

    # 将点云转换为numpy数组
    points1 = np.asarray(plane1_points)
    points2 = np.asarray(plane2_points)

    # 合并两个平面的点
    all_points = np.vstack([points1, points2])

    # 计算所有点到直线的距离
    # 使用点到直线距离公式: ||(p - p0) × d||，其中p0是直线上一点，d是方向向量
    distances = np.linalg.norm(np.cross(all_points - line_point, line_direction), axis=1)

    # 找到距离直线较近的点（例如，距离小于某个阈值的点）
    threshold = 0.5  # 距离阈值，可根据需要调整
    close_points = all_points[distances < threshold]
    
    if len(close_points) == 0:
        # 如果没有找到足够接近的点，则使用原始方法
        # 对于plane1上的点
        distances1 = np.linalg.norm(np.cross(points1 - line_point, line_direction), axis=1)
        # 找到距离直线最近的点
        closest_idx1 = np.argmin(distances1)
        closest_point1 = points1[closest_idx1]
        
        # 对于plane2上的点
        distances2 = np.linalg.norm(np.cross(points2 - line_point, line_direction), axis=1)
        # 找到距离直线最近的点
        closest_idx2 = np.argmin(distances2)
        closest_point2 = points2[closest_idx2]
        
        close_points = np.array([closest_point1, closest_point2])

    # 根据Y坐标排序，确保起点在Y轴负方向，终点在Y轴正方向
    sorted_indices = np.argsort(close_points[:, 1])
    sorted_points = close_points[sorted_indices]

    # 取Y坐标最小和最大的点作为端点
    start_point = sorted_points[0]
    end_point = sorted_points[-1]

    return start_point, end_point

if __name__ == "__main__":

    # 读取STL并采样
    mesh = o3d.io.read_triangle_mesh("a.STL")
    pcd = mesh.sample_points_uniformly(number_of_points=100000)

    # 去噪
    cl, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    pcd_clean = pcd.select_by_index(ind)
    print(f"采样后点云点数: {len(pcd.points)}, 去噪后点云点数: {len(pcd_clean.points)}")

    # 下采样
    voxel_size = 0.005
    down_pcd = pcd_clean.voxel_down_sample(voxel_size)

    # 创建坐标系
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=100, origin=[0, 0, 0])

    clouds = segment_point_cloud_by_y(down_pcd)

    line_start2end_points = []
    line_sets = []
    for index, cloud in enumerate(clouds):
        plane_clouds, plane_models, rest_cloud = mul_plane(
            cloud, max_planes=10, min_points=10000)
        
        # 如果提取到至少两个平面，计算它们的交线
        if len(plane_clouds) >= 2 and len(plane_models) >= 2:
            # 获取前两个平面的点云和模型参数
            plane1_points = np.asarray(plane_clouds[0].points)
            plane2_points = np.asarray(plane_clouds[1].points)
            plane1_model = plane_models[0]
            plane2_model = plane_models[1]
            
            # 计算两个平面的精确交线
            line_direction, line_point = compute_plane_intersection_line(
                plane1_model, plane2_model)
            
            if line_direction is not None and line_point is not None:
                
                # 找到交线与两个平面点云的交点作为端点
                start_point, end_point = find_line_endpoints_on_planes(
                    line_direction, line_point, plane1_points, plane2_points)
                line_start2end_points.append(start_point)
                line_start2end_points.append(end_point)
                print(f"第{index}个平面, 交线方向: {line_direction}, 交线上的点: {line_point}, 交线起点: {start_point}, 交线终点: {end_point}, 交线长度: {np.linalg.norm(end_point - start_point)}")

    # 处理所有收集到的点
    if line_start2end_points:
        # 转换为numpy数组
        all_points = np.array(line_start2end_points)
        
        # 按Y轴坐标排序
        sorted_indices = np.argsort(all_points[:, 1])
        sorted_points = all_points[sorted_indices]
        
        # 去除过近的点
        filtered_points = remove_close_points(sorted_points, min_distance=1)
        
        # 创建线段
        lines = []
        for i in range(len(filtered_points) - 1):
            lines.append([i, i+1])
        
        # 创建LineSet
        line_set = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(filtered_points),
            lines=o3d.utility.Vector2iVector(lines)
        )
        line_set.paint_uniform_color([1, 0, 0])  # 红色

        # 计算所有线段的总长度
        total_length = 0.0
        for line in lines:
            start_idx, end_idx = line
            start_point = filtered_points[start_idx]
            end_point = filtered_points[end_idx]
            # 计算两点间的欧几里得距离并累加到总长度
            segment_length = np.linalg.norm(end_point - start_point)
            total_length += segment_length
        
        print(f"LineSet所有线段的总长度: {total_length}")

        
        # 创建端点标记（使用球体而不是点云）
        sphere_radius = 1  # 球体半径，可根据需要调整
        spheres = []
        for point in filtered_points:
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius)
            sphere.translate(point)
            sphere.paint_uniform_color([0, 1, 0])  # 绿色
            spheres.append(sphere)
        
        # 可视化所有平面、交线和端点标记
        geometries = [coordinate_frame]
        geometries.extend(clouds)
        geometries.append(line_set)
        geometries.extend(spheres)  # 添加球体而不是点云
        
        o3d.visualization.draw_geometries(
            geometries,
            window_name="所有平面、交线和端点标记",
            width=800,
            height=600
        )