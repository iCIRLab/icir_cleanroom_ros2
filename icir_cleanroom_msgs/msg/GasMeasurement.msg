# 한 지점에서 머물며 잰 가스 측정 한 번
std_msgs/Header header          # stamp: 측정이 끝난 시각, frame_id: map
string phase                    # 'LRS' 또는 'HRS'
uint32 lap                      # LRS 몇 바퀴째인지 (HRS 중이면 마지막 바퀴 번호)
uint32 hrs_step                 # HRS 몇 번째 목표인지 (LRS 중이면 0)
geometry_msgs/Point position    # 잴 때 로봇 위치 [m]
geometry_msgs/Point cell        # 값을 넣은 GMRF 칸의 가운데 [m]
float64 value                   # 머무는 동안 모은 센서 값의 평균
uint32 samples                  # 평균에 쓴 센서 값 개수