import cv2
import numpy as np
from gpiozero import OutputDevice
import spidev
import time
import threading
from picamera2 import Picamera2

# ============================================================
# MOTOR SETUP
# ============================================================

DIR_PIN  = OutputDevice(2,  initial_value=False)
STEP_PIN = OutputDevice(3,  initial_value=False)
CS_PIN   = OutputDevice(25, initial_value=True)

spi = spidev.SpiDev()
spi.open(0, 1)
spi.max_speed_hz = 500000
spi.mode = 1

WR      = 0x80
REG_CR0 = 0x01
REG_CR1 = 0x02
REG_CR2 = 0x03
REG_CR3 = 0x09

def write_reg(reg, value):
    CS_PIN.off()
    time.sleep(0.000001)
    spi.xfer2([WR | reg, value])
    time.sleep(0.000001)
    CS_PIN.on()

def reset_settings():
    write_reg(REG_CR0, 0x00)
    write_reg(REG_CR1, 0x00)
    write_reg(REG_CR2, 0x00)
    write_reg(REG_CR3, 0x00)

def set_current_milliamps(ma):
    table = [
        (100,0x00),(174,0x01),(343,0x02),(490,0x03),
        (530,0x04),(680,0x05),(770,0x06),(870,0x07),
        (1000,0x08),(1060,0x09),(1190,0x0A),(1260,0x0B),
        (1400,0x0C),(1490,0x0D),(1680,0x0E),(1800,0x0F),
        (1980,0x10),(2100,0x11),(2360,0x12),(2500,0x13),
    ]
    code = min(table, key=lambda x: abs(x[0] - ma))[1]
    write_reg(REG_CR1, code & 0x1F)

def set_step_mode(microsteps):
    modes = {1:0b000,2:0b001,4:0b010,8:0b011,16:0b100,32:0b101,64:0b110,128:0b111}
    write_reg(REG_CR0, modes.get(microsteps, 0b100))

def enable_driver():
    write_reg(REG_CR2, 0x80)

# ============================================================
# SHARED STATE (vision → motor thread)
# ============================================================

motor_lock   = threading.Lock()
motor_error  = 0       # pixel error from center (-ve = left, +ve = right)
ball_visible = False
stop_flag    = False

# ============================================================
# MOTOR THREAD
# ============================================================

DEADBAND       = 25
STEP_DELAY     = 0.000003   # 3µs pulse width — minimum reliable for AMIS-30543
STEP_THROTTLE  = 0.000080   # 80µs between steps (~12,500 steps/sec max)
                             # tune this down if motor skips, up if too slow

# Maps pixel error magnitude → steps per motor-thread iteration
# Bigger error = more steps fired before re-checking
def error_to_steps(err_magnitude):
    if err_magnitude < 30:
        return 2
    elif err_magnitude < 80:
        return 6
    elif err_magnitude < 160:
        return 12
    else:
        return 20

def motor_thread():
    global stop_flag
    current_dir = True  # track so we only call set_direction on change

    def _set_dir(forward):
        nonlocal current_dir
        if forward != current_dir:
            # direction settle time required by AMIS-30543
            time.sleep(0.000002)
            DIR_PIN.on() if forward else DIR_PIN.off()
            time.sleep(0.000002)
            current_dir = forward

    def _step():
        STEP_PIN.on()
        time.sleep(STEP_DELAY)
        STEP_PIN.off()
        time.sleep(STEP_DELAY)
        time.sleep(STEP_THROTTLE)

    while not stop_flag:
        with motor_lock:
            err  = motor_error
            seen = ball_visible

        if seen and abs(err) > DEADBAND:
            forward = (err > 0)   # positive error = ball is RIGHT of center → move right
            _set_dir(forward)
            n = error_to_steps(abs(err))
            for _ in range(n):
                if stop_flag:
                    break
                _step()
        else:
            # No ball or inside deadband — idle without hammering the CPU
            time.sleep(0.001)

# ============================================================
# CAMERA
# ============================================================

picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(
    main={"format": "RGB888", "size": (640, 480)}
))
picam2.start()
time.sleep(0.5)  # let camera settle

FRAME_W        = 640
FRAME_CENTER_X = FRAME_W // 2
MIN_AREA       = 200

LOWER_HSV = np.array([95,  70,  90])
UPPER_HSV = np.array([140, 200, 200])

# ============================================================
# CLICK HSV DEBUG
# ============================================================

current_frame = None

def mouse_callback(event, x, y, flags, param):
    global current_frame
    if event == cv2.EVENT_LBUTTONDOWN and current_frame is not None:
        hsv_img = cv2.cvtColor(current_frame, cv2.COLOR_BGR2HSV)
        h, s, v = hsv_img[y, x]
        print(f"Clicked HSV: ({h}, {s}, {v})")

cv2.namedWindow("Tracking")
cv2.setMouseCallback("Tracking", mouse_callback)

# ============================================================
# MOTOR INIT + START THREAD
# ============================================================

CS_PIN.on()
time.sleep(0.001)
reset_settings()
set_current_milliamps(1200)
set_step_mode(16)
enable_driver()

t = threading.Thread(target=motor_thread, daemon=True)
t.start()

# ============================================================
# MAIN VISION LOOP
# ============================================================

try:
    while True:
        frame = picam2.capture_array()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        current_frame = frame.copy()

        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hsv  = cv2.GaussianBlur(hsv, (11, 11), 0)
        mask = cv2.inRange(hsv, LOWER_HSV, UPPER_HSV)
        mask = cv2.erode(mask,  None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        found = False
        err   = 0

        if contours:
            c = max(contours, key=cv2.contourArea)
            if cv2.contourArea(c) > MIN_AREA:
                found = True
                x, y, w, h = cv2.boundingRect(c)
                cx = x + w // 2
                cy = y + h // 2
                err = cx - FRAME_CENTER_X   # +ve → ball is right of center

                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                cv2.line(frame, (FRAME_CENTER_X, 0), (FRAME_CENTER_X, 480), (255, 255, 255), 1)
                cv2.putText(frame, f"Error: {err}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        else:
            cv2.putText(frame, "NO BALL", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Push updated error to motor thread
        with motor_lock:
            motor_error  = err
            ball_visible = found

        cv2.imshow("Tracking", frame)
        cv2.imshow("Mask",     mask)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    stop_flag = True
    t.join(timeout=1.0)
    cv2.destroyAllWindows()
    spi.close()
    DIR_PIN.close()
    STEP_PIN.close()
    CS_PIN.close()
