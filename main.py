import cv2
import numpy as np 
import cvlib as cv
from cvlib.object_detection import draw_bbox
from cvlib.gender_detection import detect_gender


# افتح الكاميرا وشوف في وش ولا لا ولو في اعمل مربع

cap = cv2.VideoCapture(0)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
# GENDER
gender_model_path = 'models/gender_net.caffemodel'
gender_prototxt_path = 'models/gender_deploy.prototxt.txt'
gender_net = cv2.dnn.readNetFromCaffe(gender_prototxt_path, gender_model_path)
gender_list = ['Male', 'Female']

# AGE
age_model_path = 'models/age_net.caffemodel'
age_prototxt_path = 'models/age_deploy.prototxt.txt'
age_net = cv2.dnn.readNetFromCaffe(age_prototxt_path, age_model_path)
age_intervals = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']


while True :
    ret , frame = cap.read()
    if not ret :
        break
    
    blurred_frame = cv2.GaussianBlur(frame , (25,25) , 0)
    
    gray = cv2.cvtColor(frame , cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray ,
        scaleFactor= 1.1 ,
        minNeighbors= 8
    )
    
    for (x, y, w, h) in faces:
        padding = 20
        x1 , y1 = (x - padding, y - padding)
        x2 , y2 = (x + w + padding, y + h + padding)
        
        x1 = max (0 , x1)
        y1 = max (0 , y1)
        x2 = min (frame.shape[1] , x2)
        y2 = min (frame.shape[0] , y2)
        
        face_crop = frame[y1:y2 , x1:x2]
        
        blurred_frame[y1:y2 , x1:x2] = frame[y1:y2 , x1:x2]
        
        if face_crop.size > 0 :
            try :
                # GENDER
                gender_blob = cv2.dnn.blobFromImage(face_crop, 1.0, (227, 227), (78.4263377603, 87.7689143744, 114.895847746), swapRB=False)
                gender_net.setInput(gender_blob)
                gender_preds = gender_net.forward()
                gender = gender_list[gender_preds[0].argmax()]
                confidence = gender_preds[0].max() * 100
                
                # AGE
                age_blob = cv2.dnn.blobFromImage(face_crop, 1.0, (227, 227),(78.4263377603, 87.7689143744, 114.895847746),swapRB=False)
                age_net.setInput(age_blob)
                age_preds = gender_net.forward()
                age = age_intervals[age_preds[0].argmax()]

            except Exception as e:
                gender = "Unknown"
                accuracy = 0
                age = "Unknown"


            cv2.rectangle(blurred_frame , (x1,y1) , (x2,y2) , (64,64,64) , 2)
            text_gender = f"Gender : {gender} "
            text_age = f"Age : {age} "
        
            cv2.putText(blurred_frame , text_gender , (x1,y2+30) , cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)
            cv2.putText(blurred_frame , text_age , (x1,y2+60) , cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)
        
    cv2.imshow('Face' , blurred_frame)

    if cv2.waitKey(1) == 32:
        break
    
cap.release()
cv2.destroyAllWindows()