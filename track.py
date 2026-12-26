from ultralytics import YOLO

model = YOLO("yolo26n.pt")

for result in model.track(
    source="people-detection.mp4", # video file name
    classes=[0], # people only
    device=0, # NVIDIA GPU
    stream=True, # one frame at a time, saves memory
    show=True, # live Window
): 

    ids = result.boxes.id
    print(ids.int().tolist() if ids is not None else []) 