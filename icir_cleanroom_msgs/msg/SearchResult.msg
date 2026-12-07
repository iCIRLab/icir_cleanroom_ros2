# 탐색이 끝났을 때 한 번 내보내는 결과
std_msgs/Header header          # stamp: 끝난 시각, frame_id: map
string method                   # HRS 전략 조합 이름 (예: 'M3')
bool found                      # 발원지 추정 위치가 있으면 true
geometry_msgs/Point estimate    # 발원지 추정 위치 = HRS 최고값을 잰 칸의 가운데 [m]
float64 best_value              # HRS에서 잰 가장 높은 농도 (found가 false면 NaN)
uint32 laps                     # LRS를 돈 바퀴 수
uint32 hrs_steps                # HRS에서 보낸 목표 개수
string stop_reason              # HRS가 끝난 이유
bool arrived                    # 추정 위치까지 마지막 이동에 성공했으면 true