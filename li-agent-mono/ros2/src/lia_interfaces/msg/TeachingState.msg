# Measurement/update time, not the publication time of an old snapshot.
std_msgs/Header header
uint64 request_id
bool holding
bool valid
string[] joint_names
float64[] q
float64[] dq
# Actual latched hold target; empty while freely teaching.
float64[] hold_q
