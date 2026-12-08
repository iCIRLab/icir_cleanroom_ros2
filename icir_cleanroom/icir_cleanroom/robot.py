import ast
import math
import os
import xml.etree.ElementTree as ET            # XML 파일을 읽는 파이썬 기본 도구

import yaml

from ament_index_python.packages import get_package_share_directory   # 설치된 패키지 폴더를 찾아 주는 함수
from launch_ros.actions import Node                                   # 노드 하나를 launch에 등록하는 액션

NAMESPACE = 'ns1'                             # 모든 노드를 ns1 아래에 둠

DESCRIPTION_PACKAGE = 'icir_panda_husky_description'   # 로봇 모델 파일이 있는 패키지
SCENE = 'mujoco_simulation_cleanroom.xml'     # MuJoCo가 여는 씬 파일 (클린룸 + 로봇)
MEAS_POINTS = 'cleanroom_measurement_points.xml'   # 측정 포인트 좌표 파일 (<site name="meas_...">)
ROBOT_MJCF = 'husky_panda_gas.xml'            # MuJoCo 로봇 파일: 관절과 라이다 값을 여기서 읽음 (원본은 이 파일 하나)
URDF = 'husky_panda_gas.urdf'                 # HQP 컨트롤러가 읽는 로봇 모델
RVIZ_URDF = 'husky_panda_gas_rviz_ns1.urdf'   # robot_state_publisher가 읽는 로봇 모델
EE_OFFSET_Z = 0.299                           # 팔 7번 관절에서 가스 센서 끝까지 거리 [m]

MAP = ('icir_navigation', 'maps/cleanroom/cleanroom_map.yaml')  # Nav2 지도: (패키지 이름, 패키지 안 위치)
NAV2_PARAMS = ('icir_navigation', 'config/nav2_params.yaml')    # Nav2 설정: (패키지 이름, 패키지 안 위치)
INITIAL_POSE = '0,0,0'                        # 로봇 시작 위치 (x, y, 방향)

LIDAR_SITE = 'lidar_rf'                       # MuJoCo 로봇 파일 안에서 라이다의 이름
MEAS_PREFIX = 'meas'                          # 이름이 site로 시작하는 측정 포인트


def map_file():
    """Nav2 지도 파일의 전체 경로를 돌려준다."""
    package, relative = MAP
    return os.path.join(get_package_share_directory(package), relative)

def nav2_params_file():
    """Nav2 설정 파일의 전체 경로를 돌려준다."""
    package, relative = NAV2_PARAMS
    return os.path.join(get_package_share_directory(package), relative)

def footprint_clearance():
    """로봇이 어느 방향을 봐도 벽에 안 닿는 거리 [m] = 중심에서 가장 먼 모서리 + 여유"""
    with open(nav2_params_file()) as f:
        costmap = yaml.safe_load(f)['global_costmap']['global_costmap']['ros__parameters']
    corners = ast.literal_eval(costmap['footprint'])
    return max(math.hypot(x, y) for x,y in corners) + costmap['footprint_padding']

def read_actuators(root):
    """<actuator>에서 (관절 이름, 명령 방식) 목록을 읽는다.

    <velocity> 모터는 속도로, <motor>는 힘(토크)으로 명령한다.
    예: [('f_l_drive_hinge', 'velocity'), ..., ('panda_joint1', 'effort'), ...]
    """
    actuators = []
    for act in root.find('actuator'):         # <actuator> 안의 모터를 하나씩 확인
        if act.tag is ET.Comment:             # 주석은 건너뜀
            continue
        command = 'velocity' if act.tag == 'velocity' else 'effort'
        actuators.append((act.attrib['joint'], command))
    return actuators


def read_lidar(root):
    """라이다의 레이 개수, 레이 사이 각도 [rad], 장착 위치 [x, y, z]를 읽는다.

    로봇 파일의 모양: <frame pos="x y z"><replicate count="N" euler="0 각도 0"><site name="lidar_rf"/>
    """
    for frame in root.iter('frame'):          # 모든 <frame>을 하나씩 확인
        rep = frame.find('replicate')         # 레이를 N개 복제하는 부분
        if rep is None or rep.find(f"site[@name='{LIDAR_SITE}']") is None:
            continue                          # 라이다가 아니면 다음 frame으로
        count = int(rep.attrib['count'])
        increment = float(rep.attrib['euler'].split()[1])
        pos = [float(v) for v in frame.attrib.get('pos', '0 0 0').split()]
        return count, increment, pos
    raise RuntimeError(f'{ROBOT_MJCF}에서 라이다 {LIDAR_SITE}를 찾지 못함')


def read_meas_points(path):
    """측정 포인트 파일에서 (이름 목록, 위치 목록)을 읽는다.

    <worldbody> 바로 아래의 <site name="meas_..." pos="x y z">가 측정 포인트다.
    위치는 지도 좌표 [m] (MuJoCo world 좌표 = 지도 좌표).
    위치는 [x1, y1, z1, x2, y2, z2, ...] 한 줄로 펼친다 (ROS 2 파라미터는 목록 안에 목록을 못 넣음).
    예: (['meas_1', 'meas_2'], [1.0, 0.6, 0.4, -2.0, 0.6, 0.4])
    """
    names, points = [], []
    for site in ET.parse(path).getroot().find('worldbody').findall('site'):
        name = site.attrib.get('name', '')
        if not name.startswith(MEAS_PREFIX):  # 측정 포인트가 아니면 건너뜀
            continue
        names.append(name)
        points += [float(v) for v in site.attrib['pos'].split()]
    return names, points


def ros2_control_text(scene_path, headless, actuators, lidar_count, lidar_increment):
    """만들어 둔 설명서(config/ros2_control.xml)를 읽어서 빈칸을 채운다."""
    own = get_package_share_directory('icir_cleanroom')   # 내 패키지가 설치된 폴더
    with open(os.path.join(own, 'config', 'ros2_control.xml')) as f:
        text = f.read()

    joints = '\n'.join(                       # 관절마다 한 줄씩: 명령 방식 + 읽을 값(위치, 속도, 힘)
        f'  <joint name="{joint}"><command_interface name="{command}"/>'
        '<state_interface name="position"/><state_interface name="velocity"/>'
        '<state_interface name="effort"/></joint>'
        for joint, command in actuators)

    min_angle = -math.pi                      # 첫 레이는 뒤쪽(-180도)
    max_angle = min_angle + (lidar_count - 1) * lidar_increment + 1e-6 * lidar_increment
                                              # 마지막 레이 방향 (+아주 작은 여유: 소수점 오차로 레이 하나가 빠지지 않게)

    for blank, value in [('@SCENE_PATH@', scene_path),
                         ('@HEADLESS@', headless),
                         ('@JOINTS@', joints),
                         ('@LIDAR_INCREMENT@', repr(lidar_increment)),
                         ('@LIDAR_MIN_ANGLE@', repr(min_angle)),
                         ('@LIDAR_MAX_ANGLE@', repr(max_angle))]:
        text = text.replace(blank, value)
    return text


def robot_actions(headless, measurement_points=False):
    """로봇을 띄우는 노드 4개를 목록으로 돌려준다.

    measurement_points가 True이면 측정 포인트 좌표를 HQP 컨트롤러에 넘긴다 (MuJoCo 씬은 그대로).
    모드 106에서 포인트가 팔이 닿는 거리에 들어오면 팔을 뻗어 센서 끝을 포인트에 유지한다 (베이스는 계속 주행).
    """
    desc = get_package_share_directory(DESCRIPTION_PACKAGE)   # 로봇 모델 패키지가 설치된 폴더
    robots = os.path.join(desc, 'robots')                     # 그 안의 robots 폴더
    scene_path = os.path.join(robots, SCENE)                  # MuJoCo가 열 씬 파일의 전체 경로

    robot_root = ET.parse(os.path.join(robots, ROBOT_MJCF)).getroot()   # MuJoCo 로봇 파일을 한 번만 읽음
    actuators = read_actuators(robot_root)
    lidar_count, lidar_increment, lidar_pos = read_lidar(robot_root)

    with open(os.path.join(robots, RVIZ_URDF)) as f:
        robot_desc = f.read()                 # 로봇 모델(URDF) 글을 읽음
    control = ros2_control_text(scene_path, headless, actuators, lidar_count, lidar_increment)

    controller_params = {                     # HQP 컨트롤러 설정값
        'robot_group': NAMESPACE,
        'robotiq_gripper': False,
        'mobile': True,                       # 바퀴 달린 로봇 (Husky 위의 Panda)
        'issimulation': True,                 # 실제 로봇이 아니라 시뮬레이션
        'iscalibration': False,
        'robot_urdf_path': desc,
        'robot_urdf': '/robots/' + URDF,
        'use_sim_time': True,
        'publish_odom': True,                 # 로봇 위치를 Nav2에 알려 줌
        'wheel_velocity_control': True,       # 바퀴를 속도로 움직임
        'initial_mode': 106,                  # 시작 모드: Nav2가 주는 대로 주행 + 팔은 준비 자세 유지
        'ee_offset_z': EE_OFFSET_Z,
    }
    if measurement_points:
        names, points = read_meas_points(os.path.join(robots, MEAS_POINTS))
        controller_params['meas_names'] = names      # 포인트 이름 (로그, RViz 표시용)
        controller_params['meas_points'] = points    # 포인트 위치 [x, y, z, ...]
    lx, ly, lz = lidar_pos

    return [
        Node(package='mujoco_ros2_control', executable='ros2_control_node',   # 1. MuJoCo 시뮬레이터
             namespace=NAMESPACE, output='screen',
             parameters=[
                 {'use_sim_time': True},
                 {'robot_description': control},   # 설명서가 붙은 로봇 모델
                 {'update_rate': 1000},                            # 1초에 1000번 계산
                 {'mujoco_plugins.mujoco_ros_interface.type':
                  'mujoco_ros2_control_plugins/MujocoRosInterfacePlugin'},   # HQP 컨트롤러와 토픽으로 대화하는 부품
             ],
             remappings=[('~/robot_description', 'robot_description')]),
        Node(package='robot_state_publisher', executable='robot_state_publisher',   # 2. 관절 자세를 TF로 publish
             namespace=NAMESPACE, output='screen',
             parameters=[
                 {'robot_description': robot_desc},
                 {'publish_frequency': 100.0},
                 {'ignore_timestamp': True},
                 {'use_sim_time': True},
             ]),
        Node(package='tf2_ros', executable='static_transform_publisher',   # 3. 라이다 위치를 TF로 publish
             name='lidar_static_tf', namespace=NAMESPACE, output='screen',
             arguments=['--x', str(lx), '--y', str(ly), '--z', str(lz),
                        '--frame-id', NAMESPACE + '_rviz_base_link',
                        '--child-frame-id', NAMESPACE + '_lidar_link'],
             parameters=[{'use_sim_time': True}]),
        Node(package='icir_phri_panda_husky', executable='icir_phri_panda_husky_simulation',   # 4. HQP 컨트롤러
             namespace=NAMESPACE, output='screen',
             arguments=['-keyboard'],         # 터미널에서 키보드로 모드를 바꿀 수 있게 함
             parameters=[controller_params]),
    ]
