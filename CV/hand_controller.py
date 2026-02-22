import mujoco
import mujoco.viewer
import time
import numpy as np
import sys
import cv2
import mediapipe as mp

# ==========================================
# 1. INITIALIZE MEDIAPIPE & WEBCAM (Wi-Fi)
# ==========================================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1, 
    min_detection_confidence=0.7, 
    min_tracking_confidence=0.7
)

# ---------------------------------------------------------
# ⚠️ CHANGE THIS TO THE URL SHOWN ON YOUR PHONE SCREEN
# Make sure to keep the "/video" part at the absolute end!
# ---------------------------------------------------------
IP_WEBCAM_URL = "http://10.11.210.114:8080/video"

print(f"Connecting to phone camera at: {IP_WEBCAM_URL}")
cap = cv2.VideoCapture(IP_WEBCAM_URL)

if not cap.isOpened():
    print("❌ Could not connect to phone. Are both devices on the same Wi-Fi?")
    sys.exit()

print("✅ Phone Camera and MediaPipe initialized!")
print("👋 Controls:")
print("   Move Hand Left/Right: Base Yaw")
print("   Move Hand Up/Down: Shoulder/Elbow Pitch")
print("   Pinch Thumb & Index: Close Gripper")

# ==========================================
# 2. LOAD MUJOCO XML
# ==========================================
try:
    model = mujoco.MjModel.from_xml_path("open_manipulator_x.xml")
    data = mujoco.MjData(model)
except Exception as e:
    print(f"Error loading XML: {e}")
    sys.exit()

if model.nu == 0:
    print("⚠️ ERROR: No actuators found in the XML!")
    sys.exit()

model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
mujoco.mj_forward(model, data)

current_q = np.copy(data.qpos[:6])
target_q = np.copy(current_q)

alpha = 0.2 

# ==========================================
# 3. MAIN SIMULATION LOOP
# ==========================================
with mujoco.viewer.launch_passive(model, data) as viewer:
    
    dt = model.opt.timestep
    
    while viewer.is_running():
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Lost connection to phone camera. Exiting...")
            break
            
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = hands.process(rgb_frame)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                palm_x = hand_landmarks.landmark[9].x
                palm_y = hand_landmarks.landmark[9].y
                
                thumb_tip = np.array([hand_landmarks.landmark[4].x, hand_landmarks.landmark[4].y])
                index_tip = np.array([hand_landmarks.landmark[8].x, hand_landmarks.landmark[8].y])
                
                target_q[0] = (palm_x - 0.5) * -2.5  
                target_q[1] = (palm_y - 0.5) * -1.5 
                target_q[2] = (palm_y - 0.5) * 1.5 
                
                pinch_distance = np.linalg.norm(thumb_tip - index_tip)
                
                if pinch_distance < 0.05: 
                    target_q[4], target_q[5] = -0.01, -0.01
                else:                     
                    target_q[4], target_q[5] = 0.01, 0.01

        # Resize the phone stream window so it doesn't take up your whole monitor
        display_frame = cv2.resize(frame, (640, 480))
        cv2.imshow("Phone Camera Feed", display_frame)
        cv2.waitKey(1)

        target_q = np.clip(target_q, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
        current_q = (alpha * target_q) + ((1 - alpha) * current_q)
        
        data.ctrl[:6] = current_q
        
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(dt)

cap.release()
cv2.destroyAllWindows()