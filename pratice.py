import cv2
from ultralytics import YOLO
import numpy as np
import pandas as pd
import threading
import time
from datetime import datetime
import os
os.makedirs("Logs",exist_ok=True)
Model_Dict={
    "n":"yolov8n.pt",
    "s":"yolov8s.pt",
    "m":"yolov8m.pt",
    "l":"yolov8l.pt",
    "x":"yolov8x.pt"
}
class_colour=[]
for i in range(80):
    class_colour.append((int((i%5)%256),int((i%50)%256),int((i%150)%256)))
class RealTime():

    def __init__(self):
        self.current_model="n"
        self.model=YOLO(Model_Dict[self.current_model])
        self.cap=cv2.VideoCapture(0)
        self.pre_frame_time=0.0
        self.new_frame_time=0.0
        self.fps=0.0
        self.latest_frame=None
        self.latest_result=None
        self.lock=threading.Lock()
        self.isrunning=True
        self.fps_log_data=[]

    def interfrence_thread(self,frame):
        results=self.model(frame,verbose=False)
        with self.lock:
            self.latest_frame=results
            self.latest_frame=frame
    def draw_info_box(self,frame,inference_time):
        h,w,_=frame.shape
        pannel_width=280
        pannel_height=130 
        overlay=frame.copy()
        cv2.rectangle=(overlay,(10,10),(pannel_width,pannel_height),(0,0,0),-1)
        frame[:] = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        object_count=0
        if self.latest_result:
            for box in self.latest_result[0].boxes:
                object_count+=1
        cv2.putText(frame, f"Model: YOLOv8-{self.current_model_key.upper()}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (20, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"Objects: {object_count}", (20, 100), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Inference: {inference_time:.0f}ms", (20, 125), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    def run(self):
        print("starting Real-Time Detectation")
        print("keys: n/s/m/l/x (switchmodel) || q for quiting programe ")
        while self.isrunning:
            ret,frame=self.cap.read()
            if not ret:
                print("Error TO Access")
                break
            start_time=time.time()
            thread=threading.Thread(target=self.interfrence_thread,args=(frame,))   
            thread.start()
            thread.join()
            end_time=time.time()
            inference_time_ms=(end_time-start_time)*1000
            self.new_frame_time=time.time()
            self.fps = 1 / (self.new_frame_time - self.prev_frame_time) if (self.new_frame_time - self.prev_frame_time) > 0 else 0
            self.prev_frame_time = self.new_frame_time
            with self.lock:
                if self.latest_result:
                    for box in self.latest_result[0].boxes:
                        x1,y1,x2,y2=map(int,box.xyxy[0])
                        confidence=box.conf[0]
                        class_id=int(box.cls[0])
                        class_name=self.model.names[class_id]
                        color = CLASS_COLORS[class_id % len(CLASS_COLORS)]
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        label = f"{class_name} {confidence:.2f}"
                        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, cv2.FILLED)
                        cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        self.draw_info_panel(frame, inference_time_ms)
                        cv2.imshow("YOLO Real-Time Detection", frame)
                        key = cv2.waitKey(1) & 0xFF 
                        if key == ord('q'):
                            self.is_running = False
                        elif key in [ord('n'), ord('s'), ord('m'), ord('l'), ord('x')]:
                            new_key = chr(key)
                            if new_key != self.current_model_key:
                                self.current_model_key = new_key
                                print(f"Switching to YOLOv8-{self.current_model_key.upper()}... (First load may take a moment)")
                                self.model = YOLO(Model_Dict[self.current_model_key])
if __name__ == "__main__":
    detector = RealTime()
    detector.run()
    




        






 