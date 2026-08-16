import cv2
import mediapipe as mp
import pyautogui
import subprocess
import numpy as np
import math

def move_mouse(x, y):
    subprocess.run(["ydotool", "mousemove", "-a", "-x", str(int(x)), "-y", str(int(y))])

def click_mouse():
    subprocess.run(["ydotool", "click", "0xC0"])

pyautogui.FAILSAFE = False

screen_w, screen_h = pyautogui.size()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERRO: não consegui abrir a webcam (índice 0).")
    print("Verifique se ela está conectada, se nenhum outro programa")
    print("está usando a câmera, e se seu usuário tem permissão")
    print("(grupo 'video' no Linux).")
    exit()

print("Webcam aberta com sucesso. Abrindo janela de vídeo...")

cam_w, cam_h = 640, 480
cap.set(3, cam_w)
cap.set(4, cam_h)

smoothening = 5
prev_x, prev_y = 0, 0
clicking = False

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)


    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        index_finger = hand_landmarks.landmark[8]
        x = int(index_finger.x * cam_w)
        y = int(index_finger.y * cam_h)

        thumb = hand_landmarks.landmark[4]
        thumb_x = int(thumb.x * cam_w)
        thumb_y = int(thumb.y * cam_h)

        distancia = math.hypot(thumb_x - x, thumb_y - y)

        screen_x = np.interp(x, [0, cam_w], [0, screen_w])
        screen_y = np.interp(y, [0, cam_h], [0, screen_h])

        if distancia>=40:
            curr_x = prev_x + (screen_x - prev_x) /smoothening
            curr_y = prev_y + (screen_y - prev_y) /smoothening

            max_salto = 60
            dx = curr_x - prev_x
            dy = curr_y - prev_y
            salto = math.hypot(dx, dy)
            if salto > max_salto:
                fator = max_salto / salto
                curr_x = prev_x + dx * fator
                curr_y = prev_y + dy * fator

            move_mouse(curr_x, curr_y)
            prev_x, prev_y = curr_x, curr_y
        else:
            prev_x, prev_y = screen_x, screen_y

        cv2.circle(frame, (x, y), 10, (255, 0, 255), cv2.FILLED)
        cv2.circle(frame, (thumb_x, thumb_y), 10, (255, 255, 0), cv2.FILLED)
        
        if distancia < 40:
            if not clicking:
                click_mouse()
                clicking = True
                print(f"CLIQUE disparado! distância: {int(distancia)}")
        else:
            clicking = False


    cv2.imshow("Hand Cursor - pressione 'q' para sair", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()