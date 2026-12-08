from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from icir_cleanroom.hrs import METHODS
from icir_cleanroom.robot import (INITIAL_POSE, NAMESPACE, map_file, robot_actions,
                                  footprint_clearance, nav2_params_file)

# source_seed < 0 일 때 쓰는 고정 가스소스
GAS_SOURCE = {'source_x': -5.0, 'source_y': 3.0,
              'source_strength': 1.0, 'source_sigma': 2.0}

def setup(context):
    nav = Path(get_package_share_directory('icir_navigation'))

    headless = LaunchConfiguration('headless').perform(context).lower()
    hrs_method = LaunchConfiguration('hrs_method').perform(context)
    source_seed = int(LaunchConfiguration('source_seed').perform(context))
    rviz = LaunchConfiguration('rviz').perform(context).lower() == 'true'
    measurement_points = LaunchConfiguration('measurement_points').perform(context).lower() == 'true'
    start_x, start_y, _ = (float(v) for v in INITIAL_POSE.split(','))

    return robot_actions(headless) + [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(nav / 'launch/navigation.launch.py')),
            launch_arguments=dict(
                namespace=NAMESPACE,
                map=map_file(),
                params_file=nav2_params_file(),
                slam='false',
                rviz='false',   # 클린룸 전용 RViz를 아래에서 띄움
                initial_pose=INITIAL_POSE,
            ).items()),
        Node(
            package='icir_cleanroom',
            executable='controller_node',
            namespace=NAMESPACE,
            output='screen',
            parameters=[{'use_sim_time': True,
                         'clearance': footprint_clearance(),
                         'hrs_method': hrs_method}],
        ),
        Node(
            package='icir_cleanroom',
            executable='gas_environment_node',
            namespace=NAMESPACE,
            output='screen',
            parameters=[{'use_sim_time': True, **GAS_SOURCE,
                         'source_seed': source_seed,
                         'clearance': footprint_clearance(),
                         'robot_start': [start_x, start_y]}],
        ),
    ] + ([Node(
            package='icir_cleanroom',
            executable='meas_points_node',   # 측정 포인트: HQP 컨트롤러에 보내고 RViz에 그림
            namespace=NAMESPACE,
            output='screen',
            parameters=[{'use_sim_time': True}],
        )] if measurement_points else []) + ([Node(
            package='rviz2',
            executable='rviz2',
            namespace=NAMESPACE,
            output='screen',
            arguments=['-d', str(Path(get_package_share_directory('icir_cleanroom')) / 'rviz/cleanroom.rviz')],
            parameters=[{'use_sim_time': True}],
        )] if rviz else [])

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('hrs_method', default_value='M3', choices=list(METHODS)),
        DeclareLaunchArgument('source_seed', default_value='-1'),     # 0 이상이면 시드로 가스소스를 뽑음
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('measurement_points', default_value='false'),   # true: 측정 포인트에 팔 뻗기 (모드 106)
        OpaqueFunction(function=setup),
    ])