import cv2
import mediapipe as mp
import math
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# Setup MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Setup Audio Control
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume = cast(interface, POINTER(IAudioEndpointVolume))

def draw_volume_bar(frame, vol_percent):
    """วาดหลอด volume เป็นสี่เหลี่ยม + ขยายตามค่า vol_percent"""
    h, w, _ = frame.shape
    bar_x, bar_y = 50, 120       # ตำแหน่งซ้ายบน
    bar_width, bar_height = 30, 300  # ขนาดกรอบหลอด

    # วาดพื้นหลังหลอด
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (255, 255, 255), 2)
    # วัดความสูงของหลอดสีขาว
    fill_height = int(bar_height * (vol_percent / 100))
    # วาดหลอดสีขาวตามค่า volume (จากด้านล่างขึ้น)
    cv2.rectangle(frame, (bar_x + 2, bar_y + bar_height - fill_height),
                  (bar_x + bar_width - 2, bar_y + bar_height - 2), (255, 255, 255), cv2.FILLED)
    # เขียน % volume ข้างๆหลอด
    cv2.putText(frame, f'{int(vol_percent)}%', (bar_x - 10, bar_y + bar_height + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("❌ ไม่สามารถเปิดกล้องได้")
        return

    print("✅ เปิดกล้องสำเร็จ — กด 'q' เพื่อปิด")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        vol_percent = 0
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                h_frame, w_frame, _ = frame.shape
                thumb_tip = hand_landmarks.landmark[4]
                index_tip = hand_landmarks.landmark[8]
                x1, y1 = int(thumb_tip.x * w_frame), int(thumb_tip.y * h_frame)
                x2, y2 = int(index_tip.x * w_frame), int(index_tip.y * h_frame)

                # วาดเส้นเชื่อม
                cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.circle(frame, (x1, y1), 8, (255, 0, 0), cv2.FILLED)
                cv2.circle(frame, (x2, y2), 8, (0, 0, 255), cv2.FILLED)

                # ความยาวเส้น
                length = math.hypot(x2 - x1, y2 - y1)
                vol_percent = min(max(length, 0), 100)  # 0-100%
                volume.SetMasterVolumeLevelScalar(vol_percent / 100, None)

                # แสดงความยาวเส้น
                cv2.putText(frame, f'Length: {int(length)} px', (50, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # วาดหลอด volume
        draw_volume_bar(frame, vol_percent)

        cv2.imshow("Hand Volume Control", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    main()
