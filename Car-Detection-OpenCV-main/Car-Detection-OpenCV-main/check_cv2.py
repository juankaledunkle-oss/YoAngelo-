import cv2 

for backend_name, backend in [("DSHOW",cv2.CAP_DSHOW),("MSF", cv2.CAP_MSMF), ("ANY", cv2.CAP_ANY)]:
    for index in range(4):
        cap=cv2.VideoCapture(index,backend)
        ok = False
        if cap.isOpened():
            ok, frame = cap.read()
        print(backend_name, index, "WORKS" if ok else "no")
        cap.release()

