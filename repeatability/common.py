from pathlib import Path
BASE=Path(__file__).resolve().parent
DATA=BASE.parent/'Mag4D'
names={'F1':'campus_day_fwd_01','F4':'campus_day_fwd_04','F8':'campus_day_fwd_08','F9':'campus_day_fwd_09',
'FN':'campus_night_fwd_00','R5':'campus_day_rev_05','R7':'campus_day_rev_07','RN':'campus_night_rev_11','RX':'campus_circle_night_rev_12',
'C2':'circle_day_fwd_rev_02','C6':'circle_day_fwd_rev_06','C10':'circle_day_fwd_rev_10','CN':'circle_night_fwd_rev_00','L3':'library_day_fwd_03'}
TRAIN=['F1','F4','R5','R7','C2','C6']
TEST=['F9','FN','RN','C10','CN','RX','L3']
