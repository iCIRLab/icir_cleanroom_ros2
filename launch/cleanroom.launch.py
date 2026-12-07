from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from icir_cleanroom.robot import (INITIAL_POSE, NAMESPACE, map_file, robot_actions,
                                  footprint_clearance, nav2_params_file)

GAS_SOURCE = {'source_x': -5.0, 'source_y': 3.0,
              'source_strength': 1.0, 'source_sigma': 2.0}

def setup(context):
    nav = Path(get_package_share_directory('icir_navigation'))

    headless = LaunchConfiguration('headless').perform(context).lower()

    return robot_actions(headless) + [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(nav / 'launch/navigation.launch.py')),
            launch_arguments=dict(
                namespace=NAMESPACE,
                map=map_file(),
                params_file=nav2_params_file(),
                slam='false',
                rviz='true',
                initial_pose=INITIAL_POSE,
            ).items()),
        Node(
            package='icir_cleanroom',
            executable='controller_node',
            namespace=NAMESPACE,
            output='screen',
            parameters=[{'use_sim_time': True,
                         'clearance': footprint_clearance()}],
        ),
        Node(
            package='icir_cleanroom',
            executable='gas_environment_node',
            namespace=NAMESPACE,
            output='screen',
            parameters=[{'use_sim_time': True, **GAS_SOURCE}],
        ),
    ]

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        OpaqueFunction(function=setup),
    ])