from flask import Flask, render_template, request, jsonify
import cv2
import os
import numpy as np
from PIL import Image

app = Flask(__name__)

face_detect = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
recognizer = cv2.face.LBPHFaceRecognizer_create()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/capture', methods=['POST'])
def capture():
    user_id = request.form['user_id']
    cam = cv2.VideoCapture(0)
    sampleNum = 0

    while True:
        ret, img = cam.read()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_detect.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            sampleNum += 1
            cv2.imwrite(f"dataSet/User.{user_id}.{sampleNum}.jpg", gray[y:y + h, x:x + w])
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.waitKey(100)
        cv2.imshow("Face", img)
        cv2.waitKey(1)
        if sampleNum > 30:
            break

    cam.release()
    cv2.destroyAllWindows()
    return jsonify({'status': 'success', 'message': f'Captured {sampleNum} images for user {user_id}'})


@app.route('/train', methods=['POST'])
def train():
    path = 'dataSet'
    imagePaths = [os.path.join(path, f) for f in os.listdir(path)]
    faces = []
    IDs = []

    for imagePath in imagePaths:
        faceImg = Image.open(imagePath).convert('L')
        faceNp = np.array(faceImg, 'uint8')
        ID = int(os.path.split(imagePath)[-1].split('.')[1])
        faces.append(faceNp)
        IDs.append(ID)
        cv2.imshow("training", faceNp)
        cv2.waitKey(10)

    recognizer.train(faces, np.array(IDs))
    recognizer.save('recognizer/trainingData.yml')
    cv2.destroyAllWindows()
    return jsonify({'status': 'success', 'message': 'Training completed successfully'})


@app.route('/recognize', methods=['POST'])
def recognize():
    recognizer.read("recognizer/trainingData.yml")
    cam = cv2.VideoCapture(0)
    font = cv2.FONT_HERSHEY_COMPLEX_SMALL
    names = {
        1: "Sameeksha",
        2: "Swasthika",
        3: "Pooja",
        4: "Thanmayee",
        5: "Thapaswini",
        6: "catty",
        7: "Volunteer"
    }

    while True:
        ret, img = cam.read()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_detect.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            ide, conf = recognizer.predict(gray[y:y + h, x:x + w])
            if conf < 60:
                ide = names.get(ide, "Unknown")
            else:
                ide = "Unknown"
            cv2.putText(img, str(ide), (x, y + h), font, 2, (255, 255, 255), 2)
        cv2.imshow("Face", img)
        if cv2.waitKey(1) == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()
    return jsonify({'status': 'success', 'message': 'Recognition process completed'})

if __name__ == '__main__':
    app.run(debug=True)
