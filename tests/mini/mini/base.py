from kenzu import Project

project = Project("mini", title="テスト用の小さな組立")
p = project.p
project.param("plate_t", 5.0, "板の厚み")
project.param("plate_l", 200.0, "板の長さ")
project.param("lift", 3.0, "モーターを板から浮かせる高さ")
project.param("arm_len", 80.0, "腕の長さ")
project.param("beam_t", 10.0, "片持ちばりの太さ")
