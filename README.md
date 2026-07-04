# deep_fake_detection-using-resnext-and-lstm-
DeepFake videos pose a serious threat to digital media authenticity. This project implements a two‑stage model: - ResNeXt‑50 (pretrained on ImageNet) extracts high‑level facial features from each video frame. -A stacked LSTM network learns temporal inconsistencies across the sequence of frame features, making the final classification (Real / Fake).
