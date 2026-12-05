Understanding the dataset can help us Explain the model.

Mother's and Father's occupation are categorical features where the value 0 represents "student". It is overly represented and dependent on each other (Mostly When the father was a student, the mother also was a student). We assume because it's the value 0, every time it was not filled out at all it might have gotten this value. It also seems to correlate with Application mode 39, which is for students older than 23, which would make more sense to leaave the parents occupation blank
