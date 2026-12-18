                                                                                                    
                                                 
 
                                                                                                              
                                                       
                                                                                    
                                                                                                         
                                                                                                        
 
                                                                             
                                                                                                 
                                                                      
                                                                                                    
import csv
import json
import math
import os
import sys
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime

import numpy as np
import pygame

try:
    import serial
except ImportError:
    serial = None

PORT = "COM3"
BAUD = 921600                                                                      
ACC_G_PER_COUNT = 0.000122                            
GYRO_DPS_PER_COUNT = 0.0175                                                                                 
CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sleeve_calibration.json")
ACC_SMOOTH = 0.1                                                                                   
CAM_INDEX = 0
SIDE = "right"                                                    
SESSION_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sessions")
IMU_CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imu_calibration.json")                                            
ARM_PORT = None                                                                                             
try:
    import arm_bridge                                                        
except ImportError:
    arm_bridge = None
RB_HEAD = (arm_bridge.ArmBridge.log_head(None) if arm_bridge is not None else [])
RB_LEN = len(RB_HEAD)
GRIP_HEAD = ["grip_adc", "grip_open"]                                                                                              
GRIP_ADC = (300.0, 3800.0)                                                                                                                

                                                                                          
NAMES = ["IMU 1  hand", "IMU 2  forearm", "IMU 3  upper arm"]
COLORS = [(110, 225, 140), (255, 175, 60), (90, 150, 255)]
IMU_C, CAM_C = (90, 170, 255), (245, 245, 250)                                                  
TEXT, DIM, WARN = (235, 235, 240), (140, 145, 160), (255, 210, 90)

                                                                                       
                                                                                         
                                                                 
                                                                          
                                                               
MOUNT = np.array([[0.0, -1.0, 0.0],                                      
                  [1.0, 0.0, 0.0],                                       
                  [0.0, 0.0, 1.0]])                                      
UP = np.array([0.0, 0.0, 1.0])
DOWN = -UP

W, H = 1440, 900                                                                                              
R_CAM = pygame.Rect(10, 10, 450, 338)
R_IMU = pygame.Rect(10, 358, 450, 330)
R_HELP = pygame.Rect(10, 698, 450, 192)
R_3D = pygame.Rect(470, 10, 960, 570)
R_PLOTS = pygame.Rect(470, 590, 960, 300)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def angle_between(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(unit(a) @ unit(b))))))


                                                                                                                       
SKIN = (214, 168, 138)
SLEEVE = (54, 57, 66)
BOARD = (205, 170, 120)
BODY = (86, 92, 108)
HEAD = (196, 160, 135)
LIGHT = np.array([0.3, -0.4, 0.85]) / np.linalg.norm([0.3, -0.4, 0.85])

SEGS = 14                                                         
RINGS = 9                                             


def swing(a, b):
    """Smallest rotation matrix that turns unit vector a onto unit vector b."""
    a, b = unit(np.asarray(a, float)), unit(np.asarray(b, float))
    c = float(a @ b)
    if c > 1 - 1e-9:
        return np.eye(3)
    if c < -1 + 1e-6:                                                                                   
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        n = unit(np.cross(a, ref))
        return 2 * np.outer(n, n) - np.eye(3)
    v = np.cross(a, b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def rot_about(axis, a):
    c, s = math.cos(a), math.sin(a)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


                                                                                               
                                                                                                               
def loft_arrays(s, a1, a2, segs, caps=(False, False)):
    """Elliptical tube along e3. Returns quads (N, 4, 3), wound so the normal points out of the tube."""
    th = np.linspace(0.0, 2 * math.pi, segs + 1)
    pts = np.zeros((len(s), segs + 1, 3))
    pts[:, :, 0] = a1[:, None] * np.cos(th)[None, :]
    pts[:, :, 1] = a2[:, None] * np.sin(th)[None, :]
    pts[:, :, 2] = s[:, None]
    quads = []
    for i in range(len(s) - 1):
        for j in range(segs):
            quads.append([pts[i, j], pts[i, j + 1], pts[i + 1, j + 1], pts[i + 1, j]])
    if caps[1]:
        c = np.array([0.0, 0.0, s[-1]])
        quads += [[pts[-1, j], pts[-1, j + 1], c, c] for j in range(segs)]
    if caps[0]:
        c = np.array([0.0, 0.0, s[0]])
        quads += [[pts[0, j + 1], pts[0, j], c, c] for j in range(segs)]
    return np.array(quads)


def loft(profile, s0, s1, rings=RINGS, segs=SEGS, grow=0.0, caps=(False, False)):
    """profile = rows of (s, half-width front-back, half-width side-side)."""
    P = np.array(profile, float)
    s = np.linspace(s0, s1, rings + 1)
    return loft_arrays(s, np.interp(s, P[:, 0], P[:, 1]) + grow, np.interp(s, P[:, 0], P[:, 2]) + grow, segs, caps)


def sphere(center, r, rings=6, segs=10):
    s = -r * np.cos(np.linspace(0.0, math.pi, rings + 1))
    a = np.sqrt(np.maximum(r * r - s * s, 0.0))
    q = loft_arrays(s, a, a, segs)
    return q + np.array([center[0], center[1], center[2]])


def box_quads(center, half, sub=1):
    """Axis-aligned box, every face cut into sub x sub quads, normals pointing out."""
    out = []
    center, half = np.asarray(center, float), np.asarray(half, float)
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for sg in (1, -1):
            for i in range(sub):
                for j in range(sub):
                    u0, u1 = -1 + 2 * i / sub, -1 + 2 * (i + 1) / sub
                    v0, v1 = -1 + 2 * j / sub, -1 + 2 * (j + 1) / sub
                    q = []
                    for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1)):
                        p = np.zeros(3)
                        p[a], p[b], p[c] = sg * half[a], u * half[b], v * half[c]
                        q.append(center + p)
                    out.append(q if sg == 1 else [q[0], q[3], q[2], q[1]])
    return np.array(out)


def place(quads, R, origin):
    n = quads.shape[0]
    return ((R @ quads.reshape(-1, 3).T).T + origin).reshape(n, 4, 3)


def finger(x1, base_s, len_a, len_b, r0, r1, curl_a, curl_b, tilt=None):
    """Two phalanxes in the hand's frame, curling toward the palm (-e2)."""
    Ra = rot_about(0, curl_a) if tilt is None else tilt @ rot_about(0, curl_a)
    Rb = rot_about(0, curl_b) @ Ra
    base = np.array([x1, 0.0, base_s])
    rm = 0.5 * (r0 + r1)
    qa = loft([(0, r0, r0), (len_a, rm, rm)], 0, len_a, rings=2, segs=6, caps=(True, False))
    qb = loft([(0, rm, rm), (len_b, r1, r1)], 0, len_b, rings=2, segs=6, caps=(False, True))
    return [place(qa, Ra, base), place(qb, Rb, base + Ra @ np.array([0.0, 0.0, len_a]))]


class Scene:
    def __init__(self):
        self.V, self.C, self.N, self.labels = [], [], [], []

    def add(self, quads, color):
        if len(quads) == 0:
            return
        quads = np.asarray(quads, float)
        n = np.cross(quads[:, 1] - quads[:, 0], quads[:, 3] - quads[:, 0])
        bad = np.linalg.norm(n, axis=1) < 1e-12                                                                       
        n[bad] = np.cross(quads[bad, 2] - quads[bad, 1], quads[bad, 0] - quads[bad, 1])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        self.V.append(quads)
        self.N.append(n)
        self.C.append(np.tile(np.array(color, float), (len(quads), 1)))

    def finish(self):
        self.V, self.C, self.N = np.concatenate(self.V), np.concatenate(self.C), np.concatenate(self.N)
        return self


class HumanArm:
    def __init__(self, lengths=(0.90, 0.80, 0.30)):
        self.L = lengths
        L1, L2, L3 = lengths
                                                                
        up = [(0.0, 0.17, 0.16), (0.14 * L1, 0.19, 0.175), (0.45 * L1, 0.155, 0.14), (L1, 0.115, 0.11)]
        fo = [(0.0, 0.118, 0.11), (0.25 * L2, 0.128, 0.115), (0.7 * L2, 0.098, 0.082), (L2, 0.07, 0.056)]
        self.parts = {"upper": [], "fore": [], "hand": []}
        self.parts["upper"] += [(sphere((0, 0, 0), 0.175), SKIN),
                                (loft(up, 0.0, 0.14 * L1), SKIN),
                                (loft(up, 0.12 * L1, L1, grow=0.012, caps=(False, True)), SLEEVE),
                                (sphere((0, 0, L1), 0.122), SLEEVE)]
        self.parts["fore"] += [(loft(fo, 0.0, 0.86 * L2, grow=0.01, caps=(False, True)), SLEEVE),
                               (loft(fo, 0.84 * L2, L2, caps=(False, True)), SKIN),
                               (sphere((0, 0, L2), 0.062), SKIN)]
        palm = loft([(0.0, 0.085, 0.03), (0.17, 0.095, 0.026)], 0.0, 0.17, rings=3, segs=10, caps=(True, True))
        hand = [(palm, SKIN)]
        for x1, la in ((0.063, 0.12), (0.021, 0.13), (-0.021, 0.12), (-0.063, 0.10)):                      
            lb = 0.30 - 0.17 - la if abs(la - 0.13) < 1e-9 else 0.0
            f1 = 0.55 * la + (0.0 if lb == 0 else 0.0)
            qa, qb = finger(x1, 0.165, 0.55 * la, 0.45 * la, 0.019, 0.014, math.radians(12), math.radians(32))
            hand += [(qa, SKIN), (qb, SKIN)]
        qa, qb = finger(0.088, 0.04, 0.06, 0.05, 0.023, 0.016, math.radians(10), math.radians(22),
                        tilt=rot_about(1, math.radians(38)))
        hand += [(qa, SKIN), (qb, SKIN)]
        self.parts["hand"] += hand
                                                                                            
        self.boards = {"upper": (np.array([0.0, 0.155 + 0.03, 0.5 * L1]), np.array([0.10, 0.028, 0.085])),
                       "fore": (np.array([0.0, 0.118 + 0.03, 0.45 * L2]), np.array([0.09, 0.028, 0.08])),
                       "hand": (np.array([0.0, 0.027 + 0.03, 0.085]), np.array([0.08, 0.026, 0.07]))}
        self.names = {"upper": "IMU 3", "fore": "IMU 2", "hand": "IMU 1"}
                                                                               
        self.body_parts = [(box_quads((0.0, 0.0, 1.55), (0.14, 0.52, 0.62), sub=4), BODY),
                           (sphere((0.0, 0.0, 2.44), 0.2, rings=8, segs=12), HEAD)]

    def frames(self, v_upper, v_fore, v_hand):
        """Orientation (columns e1, e2, e3) of each segment, right arm, body frame."""
        M0 = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])                                               
        down = np.array([0.0, 0.0, -1.0])
        Ru = swing(down, v_upper) @ M0
        Rf = swing(v_upper, v_fore) @ Ru
        Rh = swing(v_fore, v_hand) @ Rf
        return Ru, Rf, Rh

    def build(self, v_upper, v_fore, v_hand, origin, mirror=False, body=True):
        """World-space scene for the pose. mirror=True makes it a left arm."""
        flip = np.array([1.0, -1.0, 1.0]) if mirror else np.ones(3)
        vu, vf, vh = (unit(np.asarray(v, float)) * flip for v in (v_upper, v_fore, v_hand))
        Ru, Rf, Rh = self.frames(vu, vf, vh)
        L1, L2, _ = self.L
        elbow = L1 * vu
        wrist = elbow + L2 * vf
        frames = {"upper": (Ru, np.zeros(3)), "fore": (Rf, elbow), "hand": (Rh, wrist)}

        arm = Scene()
        for key, parts in self.parts.items():
            R, o = frames[key]
            for quads, color in parts:
                arm.add(place(quads, R, o), color)
            c, h = self.boards[key]
            arm.add(place(box_quads(c, h), R, o), BOARD)
            arm.labels.append((self.names[key], R @ (c + np.array([0.0, 0.06, 0.0])) + o))
        arm.finish()
                                                                                          
        V = arm.V * flip + origin
        N = arm.N * flip
        scene = Scene()
        scene.V, scene.N, scene.C = [V], [N], [arm.C]
        scene.labels = [(t, p * flip + origin) for t, p in arm.labels]
        if body:
            for quads, color in self.body_parts:
                scene.add(quads, color)
        return scene.finish()


def draw_scene(screen, scene, view, project, light=LIGHT, outline=True):
    """Flat-shaded, back faces skipped, far faces first."""
    V = scene.V
    xy, depth = project(V.reshape(-1, 3))
    xy = xy.reshape(-1, 4, 2)
    depth = depth.reshape(-1, 4).mean(axis=1)
    facing = (scene.N @ view.T)[:, 1] < 0                                                        
    shade = 0.38 + 0.62 * np.clip(scene.N @ light, 0.0, 1.0)
    cols = np.clip(scene.C * shade[:, None], 0, 255).astype(int)
    for i in np.argsort(-depth):
        if not facing[i]:
            continue
        pts = xy[i].tolist()
        col = tuple(cols[i])
        pygame.draw.polygon(screen, col, pts)
        if outline:
            pygame.draw.polygon(screen, col, pts, 1)                                                           


                                                                                         
def mount_for(a_hang):
    """Per-IMU mounting matrix. With no hang calibration: the nominal MOUNT. After H: the nominal MOUNT turned by the
    smallest rotation that makes this IMU read 'arm hanging' for what it saw while hanging (fixes small mounting tilt)."""
    if a_hang is None:
        return MOUNT
    return swing(MOUNT @ unit(a_hang), UP) @ MOUNT


def limb_vector(a_sensor, mount):
    """Direction the limb points (body frame: x forward, y left, z up) from one accelerometer reading.
    The accelerometer reads 'up' in the sensor's own axes. Turn that into body axes, find the smallest tilt that puts it
    back to up, and apply it to 'down' (the hanging limb). Turning about the vertical cannot be seen by gravity."""
    a_b = mount @ unit(a_sensor)
    return swing(a_b, UP) @ DOWN


def angles_of(v):
    """v = (upper arm, forearm, hand) vectors. elevation 0 = hanging, 90 = level, 180 = overhead;
    swing = direction the upper arm leans (0 forward, + left), None when it hangs/points up (undefined);
    elbow = 0 straight; wrist = 0 straight."""
    u, f, h = v
    elev = angle_between(u, DOWN)
    swing_deg = math.degrees(math.atan2(u[1], u[0])) if 10 < elev < 170 else None
    return {"elev": elev, "swing": swing_deg, "elbow": angle_between(u, f), "wrist": angle_between(f, h)}



                                                                                                                           
def mat_to_quat(R):
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        r = math.sqrt(1 + t); w = 0.5 * r; r = 0.5 / r
        q = [w, (R[2, 1] - R[1, 2]) * r, (R[0, 2] - R[2, 0]) * r, (R[1, 0] - R[0, 1]) * r]
    else:
        i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
        j, k = (i + 1) % 3, (i + 2) % 3
        r = math.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        v = [0.0] * 4
        v[1 + i] = 0.5 * r; r = 0.5 / r
        v[0] = (R[k, j] - R[j, k]) * r
        v[1 + j] = (R[j, i] + R[i, j]) * r
        v[1 + k] = (R[k, i] + R[i, k]) * r
        q = v
    n = math.sqrt(sum(x * x for x in q))
    return [x / n for x in q]


                                                                                                                  
                                                                                                                 
                                                                                                               
                                                                                        
GYRO_MAPS = [
    ("gyro z,x,y -> x,y,z  (-,+,+)", np.array([[0, 0, -1.0], [1.0, 0, 0], [0, 1.0, 0]])),
    ("gyro z,x,y -> x,y,z  (-,-,-)", np.array([[0, 0, -1.0], [-1.0, 0, 0], [0, -1.0, 0]])),
    ("gyro z,y,x -> x,y,z  (-,-,-)", np.array([[0, 0, -1.0], [0, -1.0, 0], [-1.0, 0, 0]])),
    ("gyro as printed", np.eye(3)),
]


class ImuFilter:
    """Madgwick-style 6-axis filter, one per IMU. q turns sensor axes into world axes (z up).
    Gravity keeps roll and pitch honest; the gyro carries everything gravity cannot see (which way the arm swung).
    The world heading is arbitrary (it starts at 0): the hang pose (H) fixes it relative to your body.
    Gyro offset is learned whenever the IMU is still, and gravity is trusted only when the IMU is not accelerating."""
    WIN = 100                                                                            
    BETA_REST, BETA_MOVE, DEV_GATE = 0.15, 0.02, 0.25

    def __init__(self):
        self.q = None
        self.bias = np.zeros(3)                       
        self.bias_ok = False
        self._win = []
        self.moving = False

    def update(self, a, g_dps, dt):
        a = np.asarray(a, float)
        na = float(np.linalg.norm(a))
        if self.q is None:
            if na < 0.5:
                return
            self.q = mat_to_quat(swing(a / na, UP))
            return
        self._win.append((g_dps, a))
        if len(self._win) >= self.WIN:
            G = np.array([w[0] for w in self._win]); Acc = np.array([w[1] for w in self._win])
            self._win = []
            m = G.mean(axis=0)
            still = G.std(axis=0).max() < 2.0 and Acc.std(axis=0).max() < 0.012 and abs(np.linalg.norm(Acc.mean(axis=0)) - 1) < 0.1
            if still:
                if not self.bias_ok:
                    self.bias, self.bias_ok = m.copy(), True
                else:
                    self.bias += 0.25 * (m - self.bias)
        w = (g_dps - self.bias) * (math.pi / 180.0)
        gm = float(np.linalg.norm(g_dps - self.bias))
        dev = abs(na - 1.0)
        self.moving = gm > 10.0 or dev > 0.08
        beta = self.BETA_REST if not self.moving else (self.BETA_MOVE if dev < self.DEV_GATE else 0.0)
        q0, q1, q2, q3 = self.q
        gx, gy, gz = w
        qd0 = 0.5 * (-q1 * gx - q2 * gy - q3 * gz)
        qd1 = 0.5 * (q0 * gx + q2 * gz - q3 * gy)
        qd2 = 0.5 * (q0 * gy - q1 * gz + q3 * gx)
        qd3 = 0.5 * (q0 * gz + q1 * gy - q2 * gx)
        if beta > 0 and na > 1e-6:
            ax, ay, az = a / na
            f1 = 2 * (q1 * q3 - q0 * q2) - ax
            f2 = 2 * (q0 * q1 + q2 * q3) - ay
            f3 = 2 * (0.5 - q1 * q1 - q2 * q2) - az
            s0 = -2 * q2 * f1 + 2 * q1 * f2
            s1 = 2 * q3 * f1 + 2 * q0 * f2 - 4 * q1 * f3
            s2 = -2 * q0 * f1 + 2 * q3 * f2 - 4 * q2 * f3
            s3 = 2 * q1 * f1 + 2 * q2 * f2
            sn = math.sqrt(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3)
            if sn > 1e-12:
                qd0 -= beta * s0 / sn; qd1 -= beta * s1 / sn; qd2 -= beta * s2 / sn; qd3 -= beta * s3 / sn
        q0 += qd0 * dt; q1 += qd1 * dt; q2 += qd2 * dt; q3 += qd3 * dt
        n = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3)
        self.q = [q0 / n, q1 / n, q2 / n, q3 / n]

    def matrix(self):
        """Sensor -> world rotation matrix, or None before the first sample."""
        if self.q is None:
            return None
        w, x, y, z = self.q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

def load_imu_cal():
    """Per-sensor calibration measured with imu_characterize.py: accelerometer offset (g) and scale per axis, gyro bias (dps).
    Returns None when the file is missing, so the raw sensor readings are used exactly as before."""
    try:
        with open(IMU_CAL_FILE) as fh:
            c = json.load(fh)
        off, sc = np.array(c["acc_offset_g"], float), np.array(c["acc_scale"], float)
        gb = c.get("gyro_bias_dps")
        return off, sc, (np.array(gb, float) if gb is not None else np.zeros((len(off), 3)))
    except (OSError, ValueError, KeyError, TypeError):
        return None


                                                                         
class ImuReader(threading.Thread):
    def __init__(self, port, baud, opener=None):
        super().__init__(daemon=True)
        self.port, self.baud = port, baud
        self.open_port = opener or (lambda: serial.Serial(port, baud, timeout=0.05))
        self.ser = None
        self.n = 0
        self.acc = np.zeros((3, 3))                                                                        
        self.have = False
        self.flip = np.ones(3)                                                                    
        self.gmap = GYRO_MAPS[0][1].copy()                                                  
        self.filters = [ImuFilter() for _ in range(3)]
        self.adc = None                                                                                                                           
        self.cal = load_imu_cal()                                                                   
        self.gyro_dps = np.zeros((3, 3))                                                                
        self._last_us = None
        self.raw_writer = None                                                                                       
        self.rate, self._cnt, self._t = 0.0, 0, time.time()
        self.last_rx = 0.0
        self.message = "opening " + str(port)
        self.running = True
        self.lock = threading.Lock()

    def feed_line(self, text):
        text = text.strip()
        if not text or text.startswith("#"):
            return
        try:
            vals = [int(x) for x in text.split(",")]
        except ValueError:
            return
        if len(vals) not in (13, 14, 19, 20):                                                                                         
            return
        n = (len(vals) - 1) // 6
        extra = vals[1 + 6 * n:]
        w = self.raw_writer
        if w is not None:
            w.writerow(vals)
        raw = np.array(vals[1:1 + 6 * n], dtype=float).reshape(n, 6)
        acc = raw[:, :3] * ACC_G_PER_COUNT
        gyro = raw[:, 3:6] * GYRO_DPS_PER_COUNT
        gyro_f = gyro
        if self.cal is not None and len(self.cal[0]) >= n:                                                                               
            acc = (acc - self.cal[0][:n]) * self.cal[1][:n]
            gyro_f = gyro - self.cal[2][:n]
        us = vals[0]
        dt = 0.004 if self._last_us is None else ((us - self._last_us) & 0xFFFFFFFF) / 1e6
        self._last_us = us
        if not 0.0005 < dt < 0.05:
            dt = 0.004
        flip = self.flip.copy()
        det = float(np.prod(flip))                                                                              
        with self.lock:
            self.gyro_dps[:n] = gyro
            for i in range(n):
                self.filters[i].update(acc[i] * flip, det * flip * (self.gmap @ gyro_f[i]), dt)
        with self.lock:
            if not self.have or n != self.n:
                self.acc[:n] = acc
                self.have = True
            else:
                self.acc[:n] += ACC_SMOOTH * (acc - self.acc[:n])
            self.n = n
            if extra:
                self.adc = float(extra[0])
            self.last_rx = time.time()
            self._cnt += 1
            if time.time() - self._t >= 1.0:
                self.rate, self._cnt, self._t = self._cnt / (time.time() - self._t), 0, time.time()
            self.message = ""

    def snapshot(self):
        with self.lock:
            return self.n, self.acc.copy(), self.rate, self.last_rx, self.message

    def fusion_snapshot(self):
        """(sensor->world matrices or None per IMU, raw gyro for the csv, gyro offset learned per IMU)"""
        with self.lock:
            return [f.matrix() for f in self.filters], self.gyro_dps.copy(), [f.bias_ok for f in self.filters], [f.moving for f in self.filters]

    def run(self):
        buf = b""
        while self.running:
            if self.ser is None:
                try:
                    self.ser = self.open_port()
                    buf = b""
                    self.message = ""
                except Exception as e:
                    self.message = f"cannot open {self.port}: {e}"
                    time.sleep(1.0)
                    continue
            try:
                chunk = self.ser.read(4096)
            except Exception:
                self.message = "serial connection lost, reconnecting..."
                try:
                    self.ser.close()
                except Exception:
                    pass
                self.ser = None
                time.sleep(1.0)
                continue
            if not chunk:
                continue
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for line in lines:
                self.feed_line(line.decode("ascii", "replace"))
            if len(buf) > 4096:
                buf = b""


                                                                                     
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
SH = {"left": 11, "right": 12}
EL = {"left": 13, "right": 14}
WR = {"left": 15, "right": 16}
PINKY = {"left": 17, "right": 18}
INDEX = {"left": 19, "right": 20}
HIP = {"left": 23, "right": 24}
MIN_VISIBILITY = 0.5
CAM_SMOOTH = 0.5


def body_frame(w, flip_forward=False):
    """Rows x (forward), y (person's left), z (up) from MediaPipe world landmarks (x image-right, y down, z away)."""
    l_sh, r_sh, l_hip, r_hip = w[SH["left"], :3], w[SH["right"], :3], w[HIP["left"], :3], w[HIP["right"], :3]
    y = unit(l_sh - r_sh)
    up = (l_sh + r_sh) / 2 - (l_hip + r_hip) / 2
    z = unit(up - (up @ y) * y)
    x = np.cross(y, z)
    return np.array([-x if flip_forward else x, y, z])


def arm_vectors(w, side, flip_forward=False):
    B = body_frame(w, flip_forward)
    sh, el, wr = w[SH[side]], w[EL[side]], w[WR[side]]
    tip = (w[INDEX[side], :3] + w[PINKY[side], :3]) / 2
    vis = min(sh[3], el[3], wr[3], w[INDEX[side], 3], w[PINKY[side], 3])
    return (unit(B @ (el[:3] - sh[:3])), unit(B @ (wr[:3] - el[:3])), unit(B @ (tip - wr[:3]))), float(vis)


class MediaPipePose:
    def __init__(self, model_path):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
        self.cv2, self.mp = cv2, mp
        opts = vision.PoseLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)
        self.landmarker = vision.PoseLandmarker.create_from_options(opts)
        self.last_ms = -1

    def detect(self, bgr, t_ms):
        t_ms = max(int(t_ms), self.last_ms + 1)
        self.last_ms = t_ms
        rgb = self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        res = self.landmarker.detect_for_video(img, t_ms)
        if not res.pose_landmarks or not res.pose_world_landmarks:
            return None
        a = np.array([[p.x, p.y, p.z, p.visibility] for p in res.pose_landmarks[0]])
        w = np.array([[p.x, p.y, p.z, p.visibility] for p in res.pose_world_landmarks[0]])
        return a, w


class CameraWorker(threading.Thread):
    """Grabs frames, finds the arm, keeps the newest result. Frame and pose are injectable so it can be tested."""

    def __init__(self, side=SIDE, grab=None, pose=None):
        super().__init__(daemon=True)
        self.side = side
        self.grab, self.pose = grab, pose
        self.flip_forward = False
        self.mirror = True
        self.running = True
        self.status = "starting camera..."
        self.vec = None                                                              
        self.vec_t = 0.0
        self.frame = None                                                                                        
        self.fps, self._n, self._tf = 0.0, 0, time.time()
        self.rec_path = None                                                                     
        self._writer, self._writer_path = None, None
        self.lock = threading.Lock()
        self.t0 = time.time()

    def _setup(self):
        try:
            import cv2
        except ImportError:
            self.status = "camera off: python -m pip install opencv-python mediapipe"
            return False
        self.cv2 = cv2
        if self.pose is None:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_landmarker_full.task")
            if not os.path.exists(path):
                self.status = "downloading the pose model (once)..."
                try:
                    urllib.request.urlretrieve(MODEL_URL, path)
                except Exception as e:
                    self.status = f"camera off: model download failed ({e}); put pose_landmarker_full.task next to this file"
                    return False
            try:
                self.pose = MediaPipePose(path)
            except Exception as e:
                self.status = f"camera off: mediapipe: {e}"
                return False
        if self.grab is None:
            cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(CAM_INDEX)
            if not cap.isOpened():
                self.status = f"camera off: cannot open camera {CAM_INDEX}"
                return False
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self._cap = cap
            self.grab = lambda: cap.read()[1]
        return True

    def run(self):
        if not self._setup():
            return
        cv2 = self.cv2
        while self.running:
            frame = self.grab()
            if frame is None:
                time.sleep(0.01)
                continue
            self.process(frame)
        if self._writer is not None:
            self._writer.release()

    def process(self, frame):
        cv2 = self.cv2
        t = time.time()
        det = self.pose.detect(frame, (t - self.t0) * 1000)
        status = "no person found"
        if det is not None:
            a, w = det
            vecs, vis = arm_vectors(w, self.side, self.flip_forward)
            self._skeleton(frame, a)
            if vis < MIN_VISIBILITY:
                status = f"{self.side} arm not clearly visible"
            else:
                status = "tracking"
                new = np.array(vecs)
                with self.lock:
                    self.vec = new if self.vec is None else np.array(
                        [unit(CAM_SMOOTH * o + (1 - CAM_SMOOTH) * n) for o, n in zip(self.vec, new)])
                    self.vec_t = t
        if self.mirror:
            frame = cv2.flip(frame, 1)
        self._record(frame)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with self.lock:
            self.frame, self.status = rgb, status
        self._n += 1
        if time.time() - self._tf >= 1.0:
            self.fps, self._n, self._tf = self._n / (time.time() - self._tf), 0, time.time()

    def _skeleton(self, frame, a):
        cv2 = self.cv2
        h, w = frame.shape[:2]
        pt = lambda i: (int(a[i, 0] * w), int(a[i, 1] * h))
        tip = ((pt(INDEX[self.side])[0] + pt(PINKY[self.side])[0]) // 2, (pt(INDEX[self.side])[1] + pt(PINKY[self.side])[1]) // 2)
        for p, q, col in ((pt(SH[self.side]), pt(EL[self.side]), (255, 150, 90)),
                          (pt(EL[self.side]), pt(WR[self.side]), (60, 175, 255)),
                          (pt(WR[self.side]), tip, (140, 225, 110))):
            cv2.line(frame, p, q, col, 5)
            cv2.circle(frame, p, 6, (255, 255, 255), -1)
        for s in ("left", "right"):
            cv2.circle(frame, pt(SH[s]), 5, (230, 230, 230), -1)

    def _record(self, frame):
        cv2 = self.cv2
        want = self.rec_path
        if want and self._writer is None:
            self._writer = cv2.VideoWriter(want, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (frame.shape[1], frame.shape[0]))
            self._writer_path = want
        if not want and self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._writer is not None:
            self._writer.write(frame)

    def snapshot(self):
        with self.lock:
            return self.vec.copy() if self.vec is not None else None, self.vec_t, self.frame, self.status, self.fps


                                                                                   
CSV_HEAD = (["t"] + [f"imu{k + 1}_{ax}_g" for k in range(3) for ax in "xyz"] +
            [f"imu{k + 1}_gyro_{ax}_dps" for k in range(3) for ax in "xyz"] +
            [f"imu_{s}_{ax}" for s in ("upper", "fore", "hand") for ax in "xyz"] + ["cam_valid", "cam_age_s"] +
            [f"cam_{s}_{ax}" for s in ("upper", "fore", "hand") for ax in "xyz"] + ["mode", "event"] +
            [f"tilt_{s}_{ax}" for s in ("upper", "fore", "hand") for ax in "xyz"] +
            [f"fusion_{s}_{ax}" for s in ("upper", "fore", "hand") for ax in "xyz"])


class Session:
    def __init__(self):
        os.makedirs(SESSION_DIR, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = os.path.join(SESSION_DIR, f"session_{stamp}.csv")
        self.video_path = os.path.join(SESSION_DIR, f"session_{stamp}.mp4")
        self.f = open(self.csv_path, "w", newline="")
        self.w = csv.writer(self.f)
        self.raw_path = os.path.join(SESSION_DIR, f"session_{stamp}_raw.csv")
        self.raw_f = open(self.raw_path, "w", newline="")
        self.raw_w = csv.writer(self.raw_f)
        self.raw_w.writerow(["t_us"] + [f"imu{k + 1}_{c}" for k in range(3) for c in ("ax", "ay", "az", "gx", "gy", "gz")] + ["adc0"])
        self.w.writerow(CSV_HEAD + TwinController.LOG_HEAD + TargetPractice.LOG_HEAD + RB_HEAD + GRIP_HEAD)
        self.t0 = time.time()
        self.rows = []

    def add(self, acc_g, gyro, imu_v, cam_v, cam_age, mode="", tilt_v=None, fusion_v=None, event="", extra=None):
        """acc_g and gyro (3,3) as reported; imu_v (upper, fore, hand) as drawn; cam_v the same or None."""
        row = [round(time.time() - self.t0, 4)] + [round(float(x), 5) for x in acc_g.reshape(-1)]
        row += [round(float(x), 4) for x in gyro.reshape(-1)]
        row += [round(float(x), 5) for v in imu_v for x in v]
        ok = cam_v is not None
        row += [int(ok), round(cam_age, 3) if ok else ""]
        row += [round(float(x), 5) for v in cam_v for x in v] if ok else [""] * 9
        row += [mode, event]
        row += [round(float(x), 5) for v in tilt_v for x in v] if tilt_v is not None else [""] * 9
        row += [round(float(x), 5) for v in fusion_v for x in v] if fusion_v is not None else [""] * 9
        row += list(extra) if extra is not None else [""] * (len(TwinController.LOG_HEAD) + len(TargetPractice.LOG_HEAD) + RB_LEN + len(GRIP_HEAD))
        self.w.writerow(row)
        self.rows.append((row[0], imu_v, cam_v if ok else None))

    def close(self):
        self.f.close()
        self.raw_f.close()
        return self.summary()

    def summary(self):
        """Mean absolute difference between IMU and camera angles, and how late the camera is."""
        pairs = [(t, angles_of(i), angles_of(c)) for t, i, c in self.rows if c is not None]
        if len(pairs) < 20:
            return "recorded, but the camera saw you in too few frames to compare"
        out = []
        for key, label in (("elev", "shoulder raise"), ("elbow", "elbow"), ("wrist", "wrist")):
            e = np.array([abs(a[key] - b[key]) for _, a, b in pairs])
            out.append(f"{label} {e.mean():.1f} deg")
        sw = [abs(((a["swing"] - b["swing"]) + 180) % 360 - 180) for _, a, b in pairs
              if a["swing"] is not None and b["swing"] is not None]
        if len(sw) > 10:
            out.append(f"swing {np.mean(sw):.1f} deg")
        lag = best_lag(self.rows)
        s = "mean difference IMU vs camera: " + ", ".join(out)
        if lag is not None:
            s += f"; the camera lags the IMU by about {lag * 1000:.0f} ms"
        return s


def best_lag(rows, max_s=0.6):
    """Seconds the camera is behind the IMU: shift the camera elevation until it matches the IMU elevation best."""
    ts = np.array([r[0] for r in rows])
    if len(ts) < 60:
        return None
    grid = np.arange(ts[0], ts[-1], 0.05)
    imu = np.array([angles_of(r[1])["elev"] for r in rows])
    ok = np.array([r[2] is not None for r in rows])
    cam = np.array([angles_of(r[2])["elev"] if r[2] is not None else np.nan for r in rows])
    if ok.sum() < 40:
        return None
    imu_g = np.interp(grid, ts, imu)
    cam_g = np.interp(grid, ts[ok], cam[ok])
    best, best_e = None, 1e9
    for lag in np.arange(-max_s, max_s + 1e-9, 0.05):
        shifted = np.interp(grid - lag, grid, cam_g, left=np.nan, right=np.nan)                                         
        m = ~np.isnan(shifted)
        if m.sum() < 20:
            continue
        e = np.abs(shifted[m] - imu_g[m]).mean()
        if e < best_e:
            best, best_e = lag, e
    return best


                                                                          
def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])



                                                                                                   
                                                                                                                
                                                                                                           
TWIN_JOINTS = [("shoulder_pan", (0, -0.0452, 0.0165), (1.57079, 0, 0), (0, 1, 0), -2.0, 2.0),
               ("shoulder_lift", (0, 0.1025, 0.0306), (-1.8, 0, 0), (1, 0, 0), 0.0, 3.5),
               ("elbow_flex", (0, 0.11257, 0.028), (1.57079, 0, 0), (1, 0, 0), -3.14158, 0.0),
               ("wrist_flex", (0, 0.0052, 0.1349), (-1, 0, 0), (1, 0, 0), -2.5, 1.2),
               ("wrist_roll", (0, -0.0601, 0), (0, 1.57079, 0), (0, 1, 0), -3.14158, 3.14158)]
TWIN_JAW = ((-0.0202, -0.0244, 0), (0, 3.14158, 0), (0, 0, 1))                                                 
TWIN_MID = {n: (lo + hi) / 2 for n, _, _, _, lo, hi in TWIN_JOINTS}                                                
                                                                                                            
                                                                                                                    
                                                                           
TWIN_LIMITS = {"pan": 106.95, "lift": 100.88, "elbow": 97.45, "wrist": 93.89}
TWIN_ROLL_LIMIT = 170.0                                                                                                                    
TWIN_SPEED = 300.0                                                                
TWIN_SCALE = 6.5                                                      
TWIN_YELLOW, TWIN_DARK = (240, 195, 40), (45, 45, 50)
TWIN_TABLE = (150, 112, 72)                                                      
TWIN_WORKSPACE_COLOR = (255, 214, 90)
TWIN_TARGET_COLOR = (90, 220, 255)
TWIN_PARTS = [(0, ("Base", "Base_Motor")), (1, ("Rotation_Pitch", "Rotation_Pitch_Motor")),
              (2, ("Upper_Arm", "Upper_Arm_Motor")), (3, ("Lower_Arm", "Lower_Arm_Motor")),
              (4, ("Wrist_Pitch_Roll", "Wrist_Pitch_Roll_Motor")), (5, ("Fixed_Jaw", "Fixed_Jaw_Motor")),
              (6, ("Moving_Jaw",))]                                                                                                     
_HERE = os.path.dirname(os.path.abspath(__file__))
TWIN_ASSET_DIRS = [os.path.join(_HERE, "SO-ARM100", "Simulation", "SO100", "assets"), os.path.join(_HERE, "assets"),
                   os.path.join(_HERE, "stl"), _HERE]
TWIN_TRIANGLES = 7500                                                               


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_rot(ax, a):
    x, y, z = ax
    c, s = math.cos(a), math.sin(a)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def twin_frames(joint_deg, jaw=0.5):
    """joint_deg: pan/lift/elbow/wrist in degrees from the middle pose (no limits applied). Returns the 4x4 frames
    base, shoulder, upper arm, lower arm, wrist, gripper, jaw (URDF model frame: forward = -Y, left = +X, up = +Z)."""
    q = dict(TWIN_MID)
    for key, name in (("pan", "shoulder_pan"), ("lift", "shoulder_lift"), ("elbow", "elbow_flex"), ("wrist", "wrist_flex"), ("roll", "wrist_roll")):
        q[name] = TWIN_MID[name] + math.radians(joint_deg.get(key, 0.0))
    T = np.eye(4)
    out = [T.copy()]
    for name, xyz, r, ax, lo, hi in TWIN_JOINTS:
        A = np.eye(4)
        A[:3, :3] = _rpy(*r)
        A[:3, 3] = xyz
        B = np.eye(4)
        B[:3, :3] = _axis_rot(ax, q[name])
        T = T @ A @ B
        out.append(T.copy())
    xyz, r, ax = TWIN_JAW
    A = np.eye(4)
    A[:3, :3] = _rpy(*r)
    A[:3, 3] = xyz
    B = np.eye(4)
    B[:3, :3] = _axis_rot(ax, jaw)
    out.append(T @ A @ B)
    return out


def _model_to_scene_R():
    """URDF model frame -> simulation frame (x forward, y left, z up): forward = -Y, left = +X."""
    return np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _link_angles(deg):
    """Angles (deg from straight up, forward positive, in the arm's plane) of the robot's upper arm, forearm and hand."""
    F = twin_frames(deg)
    P = [f[:3, 3] for f in F[2:6]]
    return [math.degrees(math.atan2(-(b - a)[1], (b - a)[2])) for a, b in zip(P, P[1:])]


_MID_ANGLES = None                                                                                                         


                                                                                   
TWIN_HUMAN_LEN = (0.30, 0.27, 0.09)                                                             
                                                                                                                      
                                                                                                       
                                                                                                                         
                                                                                                               
                                                                              
                                                                                                                                       
                                                                                                                            
WS_X0, WS_K = 0.16, 0.40
WS_Z0, WS_ZSPAN = 0.012, 0.25                                                                                           
WS_RZ_LOW, WS_KZ = -0.62, 0.50                                                                                                                   
WS_X_MIN = 0.12                                                                                         
TWIN_HOME_TARGET = (0.18, 0.10)                                                                                  
TWIN_CLEAR = 0.008                                                                                                         
TWIN_SMOOTH = 0.35                                                                        

                                                                                                                       
                                                                                                                         
                                                                                                                        
                                                                                                                
TWIN_CAPS = [
             (0, (0.0000, -0.0230, 0.0330), (0.0000, -0.0230, 0.0330), 0.0520),         
             (1, (0.0000, 0.0277, 0.0212), (0.0000, 0.0380, 0.0217), 0.0305),             
             (1, (0.0000, 0.0380, 0.0217), (0.0000, 0.0757, 0.0233), 0.0325),             
             (1, (0.0000, 0.0757, 0.0233), (0.0000, 0.0847, 0.0237), 0.0318),             
             (2, (0.0000, 0.0229, 0.0148), (0.0000, 0.0343, 0.0162), 0.0395),              
             (2, (0.0000, 0.0343, 0.0162), (0.0000, 0.0809, 0.0220), 0.0427),              
             (2, (0.0000, 0.0809, 0.0220), (0.0000, 0.0916, 0.0233), 0.0402),              
             (3, (0.0000, 0.0005, 0.0229), (0.0000, 0.0007, 0.0296), 0.0355),              
             (3, (0.0000, 0.0007, 0.0296), (0.0000, 0.0018, 0.0682), 0.0351),              
             (3, (0.0000, 0.0018, 0.0682), (0.0000, 0.0029, 0.1068), 0.0279),              
             (3, (0.0000, 0.0029, 0.1068), (0.0000, 0.0033, 0.1207), 0.0275),              
             (4, (0.0000, -0.0201, 0.0000), (0.0000, -0.0253, 0.0000), 0.0353),          
             (4, (0.0000, -0.0253, 0.0000), (0.0000, -0.0306, 0.0000), 0.0353),          
             (5, (0.0000, -0.0323, 0.0000), (0.0000, -0.0349, 0.0000), 0.0359),            
             (5, (0.0000, -0.0349, 0.0000), (0.0000, -0.0699, 0.0000), 0.0367),            
             (5, (0.0000, -0.0699, 0.0000), (0.0000, -0.0815, 0.0000), 0.0260),            
             (6, (0.0000, -0.0123, 0.0000), (0.0000, -0.0356, 0.0000), 0.0248),        
             (6, (0.0000, -0.0356, 0.0000), (0.0000, -0.0702, 0.0000), 0.0121),        
            ]
TWIN_CAP_NAMES = ["base", "shoulder", "upper arm", "lower arm", "wrist", "gripper", "jaw"]
_ADJ = {(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (4, 6)}                                              
_CF = np.array([c[0] for c in TWIN_CAPS])
_CP0 = np.array([c[1] for c in TWIN_CAPS], float)
_CP1 = np.array([c[2] for c in TWIN_CAPS], float)
_CR = np.array([c[3] for c in TWIN_CAPS], float)
_PAIRS = [(a, b) for a in range(len(TWIN_CAPS)) for b in range(a + 1, len(TWIN_CAPS))
          if _CF[a] != _CF[b] and (min(_CF[a], _CF[b]), max(_CF[a], _CF[b])) not in _ADJ]
_IA = np.array([p[0] for p in _PAIRS])
_IB = np.array([p[1] for p in _PAIRS])
TWIN_TABLE_CLEAR = 0.002                                                                                


def _segdist(p1, q1, p2, q2):
    """Closest distance between segment p1-q1 and p2-q2, for rows of 3-vectors."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = (d1 * d1).sum(1), (d2 * d2).sum(1), (d2 * r).sum(1)
    c, b = (d1 * r).sum(1), (d1 * d2).sum(1)
    den = a * e - b * b
    with np.errstate(all="ignore"):
        s = np.where(den > 1e-12, np.clip((b * f - c * e) / den, 0, 1), 0.0)
        t = (b * s + f) / np.where(e > 1e-12, e, 1.0)
        a1 = np.where(a > 1e-12, a, 1.0)
        s = np.where(t < 0, np.clip(-c / a1, 0, 1), np.where(t > 1, np.clip((b - c) / a1, 0, 1), s))
    t = np.clip(t, 0, 1)
    return np.linalg.norm((p1 + d1 * s[:, None]) - (p2 + d2 * t[:, None]), axis=1)


def twin_collisions(deg, clear=TWIN_CLEAR):
    """Pairs of links closer than `clear` (names), and links in the table (names). Model frame, table at z = 0."""
    F = twin_frames(deg)
    Rm = np.stack([F[i][:3, :3] for i in range(7)])
    T = np.stack([F[i][:3, 3] for i in range(7)])
    W0 = np.einsum("nij,nj->ni", Rm[_CF], _CP0) + T[_CF]
    W1 = np.einsum("nij,nj->ni", Rm[_CF], _CP1) + T[_CF]
    gap = _segdist(W0[_IA], W1[_IA], W0[_IB], W1[_IB]) - _CR[_IA] - _CR[_IB]
    names = sorted({f"{TWIN_CAP_NAMES[min(_CF[a], _CF[b])]} / {TWIN_CAP_NAMES[max(_CF[a], _CF[b])]}"
                    for a, b, g in zip(_IA, _IB, gap) if g < clear})
    low = np.minimum(W0[:, 2], W1[:, 2]) - _CR
    table = sorted({TWIN_CAP_NAMES[_CF[k]] for k in range(len(_CF)) if _CF[k] > 0 and low[k] < TWIN_TABLE_CLEAR})
    return names, table


                                                                                                          
def _planar_consts():
    F = twin_frames({"pan": 0, "lift": 0, "elbow": 0, "wrist": 0})
    P = [f[:3, 3] for f in F]
    q = [np.array([-(p[1] - P[1][1]), p[2]]) for p in P[1:6]]                                               
    mu, mf, mh = _link_angles({})
    return {"P2": q[1], "Lu": float(np.linalg.norm(q[2] - q[1])), "Lf": float(np.linalg.norm(q[3] - q[2])),
            "Lw": float(np.linalg.norm(q[4] - q[3])), "mu": mu, "mf": mf, "mh": mh, "tip": 0.10}


_PC = None


def _pc():
    global _PC
    if _PC is None:
        _PC = _planar_consts()
    return _PC


def _e2(a_deg):
    a = np.radians(a_deg)
    return np.stack([np.sin(a), np.cos(a)], axis=-1)


def planar_tip(lift, elbow, wrist):
    """Gripper tip (forward from the turning axis, height) for joint angles in degrees from the middle pose."""
    c = _pc()
    au = c["mu"] + lift
    af = au + (c["mf"] - c["mu"]) + elbow
    ah = af + (c["mh"] - c["mf"]) + wrist
    return c["P2"] + c["Lu"] * _e2(au) + c["Lf"] * _e2(af) + (c["Lw"] + c["tip"]) * _e2(ah)


def twin_ik(rho, z, pitch, prev, lim, hold=None, commit=True):
    """(lift, elbow, wrist) in degrees that put the gripper tip at (rho, z) inside the limits `lim`, with the gripper
    pitched (from straight up, forward positive) as close to `pitch` as possible and close to the previous angles.
    None if the point cannot be reached.
    `hold` (a dict) remembers which of the two elbow configurations was used last: it keeps that one unless it can no longer
    reach the point inside the limits or its gripper pitch gets clearly worse (BRANCH_MARGIN deg) than the other one, so the
    arm does not flip between the two when both are about equally good. commit=False asks without changing what is remembered."""
    c = _pc()
    ah = np.arange(-179.0, 180.0, 1.5)
    tip = np.array([rho, z])
    P4 = tip[None, :] - (c["Lw"] + c["tip"]) * _e2(ah)
    d = P4 - c["P2"][None, :]
    D = np.linalg.norm(d, axis=1)
    ok = (D <= c["Lu"] + c["Lf"] - 1e-6) & (D >= abs(c["Lu"] - c["Lf"]) + 1e-6)
    if not ok.any():
        return None
    ah, P4, d, D = ah[ok], P4[ok], d[ok], D[ok]
    th = np.degrees(np.arctan2(d[:, 0], d[:, 1]))
    al = np.degrees(np.arccos(np.clip((c["Lu"] ** 2 + D ** 2 - c["Lf"] ** 2) / (2 * c["Lu"] * D), -1, 1)))
    sols = []
    for sg in (1, -1):
        au = th + sg * al
        v = P4 - (c["P2"][None, :] + c["Lu"] * _e2(au))
        af = np.degrees(np.arctan2(v[:, 0], v[:, 1]))
        sols.append(np.stack([(au - c["mu"] + 180) % 360 - 180,
                              ((af - au) - (c["mf"] - c["mu"]) + 180) % 360 - 180,
                              ((ah - af) - (c["mh"] - c["mf"]) + 180) % 360 - 180, ah, np.full(len(ah), float(sg))], axis=1))
    S = np.vstack(sols)
                                                                                                                                
                                                                                                                      
                                                      
    for mg in (LIM_MARGIN, 0.0):
        ok2 = (np.abs(S[:, 0]) <= lim["lift"] - mg) & (np.abs(S[:, 1]) <= lim["elbow"] - mg) & (np.abs(S[:, 2]) <= lim["wrist"] - mg)
        if ok2.any():
            S = S[ok2]
            break
    else:
        return None
                                                                                                                              
                                                                                                                             
                                 
    n_pm = {sg: int((S[:, 4] == sg).sum()) for sg in (1.0, -1.0)}
    if n_pm[1.0] and n_pm[-1.0]:
        b_old = hold.get("b") if hold is not None else None
        thin = [sg for sg in (1.0, -1.0) if n_pm[sg] < (BRANCH_STAY if sg == b_old else BRANCH_ENTER)]
        if len(thin) == 1:
            S = S[S[:, 4] != thin[0]]
    cost = ((S[:, 3] - pitch + 180) % 360 - 180) ** 2
    if prev is not None:
        cost = cost + 0.02 * ((S[:, 0] - prev[0]) ** 2 + (S[:, 1] - prev[1]) ** 2 + (S[:, 2] - prev[2]) ** 2)
    i = int(np.argmin(cost))
    if hold is not None:
        b = hold.get("b")
        if b is not None and S[i, 4] != b:
            same = S[:, 4] == b
            if same.any():
                j = int(np.argmin(np.where(same, cost, np.inf)))
                if cost[j] <= cost[i] + BRANCH_MARGIN ** 2:                                                            
                    i = j
        if commit:
            hold["b"] = float(S[i, 4])
    return S[i, :3]


F_MATCHES_CAMERA = False                                                                                                                        
LIM_MARGIN = 4.0                                                                                                                    
BRANCH_ENTER, BRANCH_STAY = 8, 4                                                                                                
BRANCH_MARGIN = 40.0                                                                                                    
SHOULDER_GAIN = 1.3                                                                                                                 
MAP_FILE = os.path.join(_HERE, "workspace_calibration.json")


def load_map(ctrl):
    try:
        with open(MAP_FILE) as fh:
            m = json.load(fh)
        if set(m) == set(ctrl.map):
            ctrl.map = {k: float(v) for k, v in m.items()}
            return True
    except (OSError, ValueError):
        pass
    return False


def save_map(ctrl):
    with open(MAP_FILE, "w") as fh:
        json.dump(ctrl.map, fh, indent=1)


class TargetPractice:
    """Five points on the table, one at a time. Move your hand so the gripper tip reaches the point and hold it there.
    Records how close you get and how fast, and fits the mapping numbers to the poses you actually used."""

    N, SUCCESS_MM, HOLD_S, TIMEOUT_S, PAUSE_S = 5, 15.0, 0.6, 30.0, 1.2
    LOG_HEAD = ["tr_point", "tr_x", "tr_y", "tr_z", "tr_dist_mm", "tr_state"]

    def __init__(self, ctrl, clock=time.time):
        self.ctrl, self.clock = ctrl, clock
        self.state = "idle"                                                   
        self.points, self.i, self.results, self.samples = [], 0, [], []
        self.t_start = self.t_hold = self.t_pause = 0.0
        self.min_d = 1e9
        self.dist = None
        self.fit, self.fit_text, self.paths = None, "", []
        self.msg = ""
        self.frames, self.rows_f = None, None

                 
    def comfortable(self, p, easy=False):
        """Can your arm get the tip here without stretching or lifting the hand above the shoulder? (right arm, current mapping)"""
        m = self.ctrl.map
        r = np.array([(p[0] - m["ax"]) / m["kx"], (p[1] - m["ay"]) / m["ky"], (p[2] - m["az"]) / m["kz"]])
        horiz = math.hypot(r[0], r[1])
        az = math.degrees(math.atan2(r[1], r[0]))                                                                         
        if easy:
            return 0.25 < horiz < 0.45 and -35 < az < 15 and -0.55 < r[2] < -0.25
        return horiz < 0.50 and np.linalg.norm(r) < 0.62 and -70 < az < 40 and WS_RZ_LOW <= r[2] <= -0.10

    def make_points(self, rng):
        pts, tries = [], 0
        last = None
        while len(pts) < self.N and tries < 20000:
            tries += 1
            p = np.array([rng.uniform(0.15, 0.38), rng.uniform(-0.17, 0.12), rng.uniform(0.02, 0.22)])
            if last is not None and np.linalg.norm(p - last) < 0.10:
                continue
            if not self.comfortable(p, easy=not pts):                                                                         
                continue
            rho, phi = math.hypot(p[0], p[1]), math.degrees(math.atan2(p[1], p[0]))
            ok = False
            for pitch in (180.0, 135.0, 100.0):
                sol = twin_ik(rho, p[2], pitch, None, TWIN_LIMITS)
                if sol is not None:
                    h, t = twin_collisions({"pan": phi, "lift": sol[0], "elbow": sol[1], "wrist": sol[2]})
                    if not h and not t:
                        ok = True
                        break
            if ok:
                pts.append(p)
                last = p
        return pts

    def start(self, rng=None):
        rng = rng or np.random.default_rng()
        self.points = self.make_points(rng)
        if len(self.points) < self.N:
            self.msg = "could not place the points"
            return
        self.i, self.results, self.samples, self.fit, self.fit_text = 0, [], [], None, ""
        self.stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs(SESSION_DIR, exist_ok=True)
        self.frames = open(os.path.join(SESSION_DIR, f"practice_{self.stamp}_frames.csv"), "w", newline="")
        self.rows_f = csv.writer(self.frames)
        self.rows_f.writerow(["t", "point", "px", "py", "pz", "tip_x", "tip_y", "tip_z", "dist_mm", "tgt_x", "tgt_y", "tgt_z", "tgt_dist_mm",
                              "reach_x", "reach_y", "reach_z", "q_pan", "q_lift", "q_elbow", "q_wrist", "status"])
        self._begin_point()
        self.msg = ""

    def stop(self):
        if self.frames:
            self.frames.close()
            self.frames = None
        self.state = "idle"

    def _begin_point(self):
        self.state = "running"
        self.t_start, self.t_hold = self.clock(), None
        self.min_d, self.min_reach, self.min_t, self.path, self.last_tip = 1e9, None, 0.0, 0.0, None
        self.hold_reach = []

    @property
    def point(self):
        return self.points[self.i] if self.state in ("running", "pause") and self.i < len(self.points) else None

                      
    def update(self):
        c = self.ctrl
        if self.state == "idle" or not c.info:
            self.dist = None
            return
        now = self.clock()
        if self.state == "pause":
            if now - self.t_pause > self.PAUSE_S:
                self.i += 1
                if self.i >= self.N:
                    self._finish()
                else:
                    self._begin_point()
            return
        if self.state != "running":
            return
        tip = np.array(c.info["tip"])
        p = self.points[self.i]
        d = float(np.linalg.norm(tip - p)) * 1000.0
        self.dist = d
        tgt = np.array(c.target)
        if self.last_tip is not None:
            self.path += float(np.linalg.norm(tip - self.last_tip))
        self.last_tip = tip
        if d < self.min_d:
            self.min_d, self.min_reach, self.min_t = d, np.array(c.r).copy(), now - self.t_start
        self.rows_f.writerow([round(now - self.t_start, 3), self.i + 1, *np.round(p, 4), *np.round(tip, 4), round(d, 1), *np.round(tgt, 4),
                              round(float(np.linalg.norm(tgt - p)) * 1000.0, 1), *np.round(c.r, 4),
                              *[round(c.q[k], 1) for k in ("pan", "lift", "elbow", "wrist")], c.status])
        if d <= self.SUCCESS_MM:
            if self.t_hold is None:
                self.t_hold, self.t_reach = now, now - self.t_start
            self.hold_reach.append(np.array(c.r).copy())
            if now - self.t_hold >= self.HOLD_S:
                self._finish_point(True, now)
        else:
            self.t_hold, self.hold_reach = None, []
            if now - self.t_start > self.TIMEOUT_S:
                self._finish_point(False, now)

    def _finish_point(self, ok, now):
        if ok:
            r = np.mean(self.hold_reach, axis=0)
        else:
            r = self.min_reach if self.min_reach is not None else np.zeros(3)
        self.samples.append((r, self.points[self.i].copy()))
        self.results.append({"point": self.i + 1, "ok": ok, "time_s": round(now - self.t_start, 2), "min_mm": round(self.min_d, 1),
                             "t_min_s": round(self.min_t, 2), "path_cm": round(self.path * 100, 1), "x": self.points[self.i][0],
                             "y": self.points[self.i][1], "z": self.points[self.i][2]})
        self.state, self.t_pause = "pause", now

    def _finish(self):
        self.state = "done"
        if self.frames:
            self.frames.close()
            self.frames = None
        self.fit = self.fit_mapping()
        res = self.results
        with open(os.path.join(SESSION_DIR, f"practice_{self.stamp}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["point", "reached", "time_s", "closest_mm", "time_of_closest_s", "tip_path_cm", "x_m", "y_m", "z_m"])
            for r in res:
                w.writerow([r["point"], int(r["ok"]), r["time_s"], r["min_mm"], r["t_min_s"], r["path_cm"], round(r["x"], 4), round(r["y"], 4), round(r["z"], 4)])
            w.writerow([])
            w.writerow(["suggested mapping", json.dumps(self.fit["new"]) if self.fit else "none"])
            w.writerow(["mapping fit residual mm (current / tuned)", self.fit["before"] if self.fit else "", self.fit["after"] if self.fit else ""])
        self.fit_text = self.summary()

    def fit_mapping(self):
        """Least squares: which mapping numbers would have put the gripper exactly on the points, given the arm poses used."""
        if len(self.samples) < 3:
            return None
        R = np.array([r for r, _ in self.samples])
        P = np.array([p for _, p in self.samples])
        m = dict(self.ctrl.map)
        new = dict(m)
        for axis, (a, k, lo, hi) in enumerate((("ax", "kx", 0.15, 0.70), ("ay", "ky", 0.15, 0.70), ("az", "kz", 0.15, 0.90))):
            if R[:, axis].std() < 0.03:
                continue
            kk, aa = np.polyfit(R[:, axis], P[:, axis], 1)
            kk = max(lo, min(hi, kk))
            aa = float(np.mean(P[:, axis] - kk * R[:, axis]))
            new[a], new[k] = aa, float(kk)
        def err(mp):
            X = mp["ax"] + mp["kx"] * R[:, 0]
            Y = mp["ay"] + mp["ky"] * R[:, 1]
            Z = np.clip(mp["az"] + mp["kz"] * R[:, 2], WS_Z0, WS_Z0 + WS_ZSPAN)
            return float(np.mean(np.linalg.norm(np.stack([X, Y, Z], 1) - P, axis=1)) * 1000.0)
        return {"old": m, "new": new, "before": round(err(m), 1), "after": round(err(new), 1)}

    def apply_fit(self):
        if self.fit:
            self.ctrl.map = dict(self.fit["new"])
            save_map(self.ctrl)
            self.msg = "tuned mapping applied and saved (workspace_calibration.json)"

    def summary(self):
        ok = [r for r in self.results if r["ok"]]
        t = [r["time_s"] for r in ok]
        s = f"{len(ok)}/{self.N} reached within {self.SUCCESS_MM:.0f} mm"
        s += f", closest on average {np.mean([r['min_mm'] for r in self.results]):.0f} mm"
        if t:
            s += f", mean time {np.mean(t):.1f} s"
        return s

    def log_row(self):
        p = self.point
        if p is None:
            return [""] * len(self.LOG_HEAD)
        return [self.i + 1, *[round(float(x), 4) for x in p], round(self.dist, 1) if self.dist is not None else "", self.state]


class TwinController:
    """Turns the sleeve's three limb vectors into robot joint angles that respect the servo limits, the speed cap,
    the table and the robot's own links. `info` holds everything worth logging after each step()."""

    LOG_HEAD = (["tw_reach_x", "tw_reach_y", "tw_reach_z", "tw_tgt_x", "tw_tgt_y", "tw_tgt_z", "tw_pitch_deg"] +
                [f"tw_ik_{k}" for k in ("pan", "lift", "elbow", "wrist")] + [f"tw_q_{k}" for k in ("pan", "lift", "elbow", "wrist")] + ["tw_roll"] +
                ["tw_tip_x", "tw_tip_y", "tw_tip_z", "tw_tip_err_mm", "tw_status", "tw_blocked", "tw_table", "tw_at_limit", "tw_limits_on"])

    def __init__(self):
        self.limits_on = True
        self.shoulder_gain = SHOULDER_GAIN
                                                                                                                       
        self.map = {"ax": WS_X0, "kx": WS_K, "ay": 0.0, "ky": WS_K, "az": WS_Z0 - WS_KZ * WS_RZ_LOW, "kz": WS_KZ}
        self.r = None
        self.ik_hold = {}
        self.clock = time.time
        self.q = {"pan": 0.0, "lift": 0.0, "elbow": 0.0, "wrist": 0.0}
        self.roll = 0.0                                                                                                                      
        self.info = {}
        self.ready = False
        self.t = self.clock()
        self.status, self.blocked, self.table, self.at_limit, self.target = "waiting", [], [], [], None
        self.hot = set()                                                                                      

    def lim(self):
        return TWIN_LIMITS if self.limits_on else {k: 179.0 for k in TWIN_LIMITS}

    def reach_vector(self, v):
        u, f, h = v
        g = self.shoulder_gain
        if g != 1.0:                                                                                                             
            a = math.acos(max(-1.0, min(1.0, -u[2])))
            horiz = np.array([u[0], u[1], 0.0])
            n = np.linalg.norm(horiz)
            if n > 1e-6:
                a2 = min(math.pi, a * g)
                horiz = horiz / n
                u = np.array([horiz[0] * math.sin(a2), horiz[1] * math.sin(a2), -math.cos(a2)])
        return TWIN_HUMAN_LEN[0] * u + TWIN_HUMAN_LEN[1] * f + TWIN_HUMAN_LEN[2] * h

    def step(self, v, dt=None, roll=None):
        now = self.clock()
        dt = min(now - self.t, 0.1) if dt is None else dt
        self.t = now
        if roll is not None:                                                                                          
            rl = TWIN_ROLL_LIMIT if self.limits_on else 179.0
            dr = max(-rl, min(rl, roll)) - self.roll
            self.roll += max(-TWIN_SPEED * dt, min(TWIN_SPEED * dt, dr))
        u, f, h = v
        r = self.reach_vector(v)
        self.r = r if self.r is None else self.r + TWIN_SMOOTH * (r - self.r)
        m = self.map
        X = max(WS_X_MIN, m["ax"] + m["kx"] * self.r[0])
        Y = m["ay"] + m["ky"] * self.r[1]
        Z = max(WS_Z0, min(WS_Z0 + WS_ZSPAN, m["az"] + m["kz"] * self.r[2]))
        phi = math.atan2(Y, X)
        rho = math.hypot(X, Y)
        ex = np.array([math.cos(phi), math.sin(phi), 0.0])
        pitch = math.degrees(math.atan2(h @ ex, h[2]))
        lim = self.lim()
        pan = math.degrees(phi)
        status = "following"
        pan_c = max(-lim["pan"], min(lim["pan"], pan))
        if pan_c != pan:
            status = "target outside the base's turning range"
        prev = (self.q["lift"], self.q["elbow"], self.q["wrist"])
        sol = twin_ik(rho, Z, pitch, prev, lim, self.ik_hold)
        t_used = (rho, Z)
        if sol is None:                                                                                           
            status = "target out of reach: held at the edge of the workspace"
            lo, hi, best = 0.0, 1.0, None
            home = np.array(TWIN_HOME_TARGET)
            for _ in range(9):
                m = (lo + hi) / 2
                p = home + (np.array([rho, Z]) - home) * m
                s2 = twin_ik(p[0], p[1], pitch, prev, lim, self.ik_hold, False)
                if s2 is None:
                    hi = m
                else:
                    lo, best, t_used = m, s2, (p[0], p[1])
            sol = best if best is not None else np.array(prev)
        want = {"pan": pan_c, "lift": float(sol[0]), "elbow": float(sol[1]), "wrist": float(sol[2])}
                   
        cand, capped = {}, False
        for k in want:
            step = TWIN_SPEED * dt
            d = want[k] - self.q[k]
            if abs(d) > step:
                capped = True
            cand[k] = self.q[k] + max(-step, min(step, d))
        hits, table = twin_collisions(cand)
        blocked_by = []
        if hits or table:
            blocked_by = hits + ["%s / table" % n for n in table]
                                                                                                                       
                                                                                                               
            names = ("pan", "lift", "elbow", "wrist")
            best, best_d = dict(self.q), None
            for mask in (1, 2, 4, 8, 6, 12, 10, 14):                                                        
                part = {k: (cand[k] if mask >> i & 1 else self.q[k]) for i, k in enumerate(names)}
                lo, hi = 0.0, 1.0
                h2, t2 = twin_collisions(part)
                if h2 or t2:
                    for _ in range(5):
                        m = (lo + hi) / 2
                        trial = {k: self.q[k] + (part[k] - self.q[k]) * m for k in part}
                        h3, t3 = twin_collisions(trial)
                        if h3 or t3:
                            hi = m
                        else:
                            lo = m
                    part = {k: self.q[k] + (part[k] - self.q[k]) * lo for k in part}
                dist = sum((part[k] - want[k]) ** 2 for k in names)
                if best_d is None or dist < best_d:
                    best, best_d = part, dist
            cand = best
            status = "BLOCKED: " + ", ".join(blocked_by[:2])
            self.hot = {TWIN_CAP_NAMES.index(n) for b in blocked_by for n in b.split(" / ") if n in TWIN_CAP_NAMES}
        if not blocked_by:
            self.hot = set()
        self.q = cand
        self.blocked, self.table = hits, table
        self.at_limit = [k for k, l in TWIN_LIMITS.items() if abs(cand[k]) >= l - 1.5]
        tip = planar_tip(cand["lift"], cand["elbow"], cand["wrist"])
        err = math.hypot(tip[0] - t_used[0], tip[1] - t_used[1]) if not blocked_by else math.hypot(tip[0] - rho, tip[1] - Z)
        if blocked_by and not hits and err * 1000.0 < 4.0:                                                                   
            status, self.hot, blocked_by = "on the table", set(), []
        self.status = status
        self.target = (X, Y, Z)
        self.ready = True
        c = math.cos(math.radians(cand["pan"])), math.sin(math.radians(cand["pan"]))
        self.info = {"reach": self.r, "target": (X, Y, Z), "pitch": pitch, "want": want, "q": dict(cand),
                     "tip": (tip[0] * c[0], tip[0] * c[1], tip[1]), "err_mm": err * 1000.0, "status": status,
                     "blocked": hits, "table": table, "at_limit": self.at_limit, "capped": capped}
        return self.q

    def mirror(self, q):
        """Show the REAL arm (joint angles read from the servos): same collision check and red parts, nothing is commanded."""
        self.q = {k: float(q[k]) for k in ("pan", "lift", "elbow", "wrist")}
        hits, table = twin_collisions(self.q)
        names = hits + ["%s / table" % n for n in table]
        self.hot = {TWIN_CAP_NAMES.index(n) for b in names for n in b.split(" / ") if n in TWIN_CAP_NAMES}
        self.blocked, self.table = hits, table
        self.at_limit = [k for k, l in TWIN_LIMITS.items() if abs(self.q[k]) >= l - 1.5]
        tip = planar_tip(self.q["lift"], self.q["elbow"], self.q["wrist"])
        c = math.cos(math.radians(self.q["pan"])), math.sin(math.radians(self.q["pan"]))
        self.status = "REAL ARM: " + ("COLLISION in the model: " + ", ".join(names[:2]) if hits else "free") + (" (on table)" if table and not hits else "")
        self.target = (tip[0] * c[0], tip[0] * c[1], tip[1])
        self.info = {"reach": self.r if self.r is not None else np.zeros(3), "target": self.target, "pitch": 0.0, "want": dict(self.q), "q": dict(self.q),
                     "tip": self.target, "err_mm": 0.0, "status": self.status, "blocked": hits, "table": table, "at_limit": self.at_limit, "capped": False}
        self.ready = True

    def log_row(self):
        i = self.info
        if not i:
            return [""] * len(self.LOG_HEAD)
        rr = lambda x, n=4: round(float(x), n)
        return ([rr(x) for x in i["reach"]] + [rr(x) for x in i["target"]] + [rr(i["pitch"], 1)] +
                [rr(i["want"][k], 1) for k in ("pan", "lift", "elbow", "wrist")] + [rr(i["q"][k], 1) for k in ("pan", "lift", "elbow", "wrist")] + [rr(self.roll, 1)] +
                [rr(x) for x in i["tip"]] + [rr(i["err_mm"], 1), i["status"], ";".join(i["blocked"]), ";".join(i["table"]),
                                              ";".join(i["at_limit"]), int(self.limits_on)])


                 
_STL_DT = np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")])


def load_stl(path):
    """Triangles (n, 3, 3) from a binary or text STL, in metres."""
    b = open(path, "rb").read()
    n = int.from_bytes(b[80:84], "little") if len(b) > 84 else 0
    if 84 + 50 * n == len(b):
        return np.frombuffer(b, dtype=_STL_DT, count=n, offset=84)["v"].reshape(-1, 3, 3).astype(float)
    import re
    nums = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", b)
    return np.array(nums, dtype=float).reshape(-1, 3, 3)


def reduce_mesh(tris, target):
    """Vertex clustering: snap vertices to a grid, drop the triangles that collapse. The grid is made coarser until
    about `target` triangles are left. The outward direction of every kept triangle is taken from the original."""
    if len(tris) <= target:
        return tris
    pts = tris.reshape(-1, 3)
    lo = pts.min(axis=0)
    size = float((pts.max(axis=0) - lo).max())
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    best = None
    a, b = size / 400.0, size / 8.0
    for _ in range(14):
        cell = math.sqrt(a * b)
        key = np.floor((pts - lo) / cell).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        cnt = np.bincount(inv)
        rep = np.stack([np.bincount(inv, pts[:, i]) / cnt for i in range(3)], axis=1)
        f = inv.reshape(-1, 3)
        ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
        f2 = np.sort(f[ok], axis=1)
        _, first = np.unique(f2, axis=0, return_index=True)
        keep = np.where(ok)[0][first]
        best = (rep, f[keep], keep)
        if len(keep) > target:
            a = cell
        else:
            b = cell
    rep, f, keep = best
    out = rep[f]
    n_new = np.cross(out[:, 1] - out[:, 0], out[:, 2] - out[:, 0])
    flip = (n_new * nrm[keep]).sum(axis=1) < 0
    out[flip] = out[flip][:, [0, 2, 1]]
    return out


class TwinMesh:
    """The reduced STL parts. load() can run in a thread; ready is set when it is done."""

    def __init__(self):
        self.parts, self.ready, self.error, self.dir = [], False, "", ""

    def load(self):
        try:
            d = next((p for p in TWIN_ASSET_DIRS if os.path.isfile(os.path.join(p, "Base.stl"))), None)
            if d is None:
                raise FileNotFoundError("no STL files found")
            self.dir = d
            names = [n for _, ns in TWIN_PARTS for n in ns]
            raw = {n: load_stl(os.path.join(d, n + ".stl")) for n in names}
            total = sum(len(t) for t in raw.values())
            parts = []
            for frame, ns in TWIN_PARTS:
                for n in ns:
                    tri = reduce_mesh(raw[n], max(120, int(TWIN_TRIANGLES * len(raw[n]) / total)))
                    parts.append((frame, tri, TWIN_DARK if n.endswith("_Motor") else TWIN_YELLOW))
            self.parts = parts
        except Exception as e:                                                        
            self.error = f"{type(e).__name__}: {e}"
        self.ready = True


def _strip(a, b, w, z=0.0015):
    """Thin flat quad from a to b on the table (metres, simulation frame), w wide."""
    d = np.array([b[0] - a[0], b[1] - a[1]])
    n = np.linalg.norm(d)
    if n < 1e-9:
        return None
    p = np.array([-d[1], d[0]]) / n * (w / 2)
    return np.array([[b[0] - p[0], b[1] - p[1], z], [b[0] + p[0], b[1] + p[1], z],
                     [a[0] + p[0], a[1] + p[1], z], [a[0] - p[0], a[1] - p[1], z]]) * TWIN_SCALE


def build_twin(deg, mesh, target=None, hot=(), point=None, tip=None, near=False, jaw=0.5):
    """Scene of the robot (STL parts, or boxes if there are none) on its table, the outline of the work space on the table
    and the target the gripper is being asked to reach. Simulation units; the robot's base is at the origin."""
    F = twin_frames(deg, jaw)
    M = _model_to_scene_R()
    S = TWIN_SCALE
    sc = Scene()
    sc.add(box_quads((0.30 * S, 0.0, -0.02 * S), (0.62 * S, 0.50 * S, 0.02 * S), 4), TWIN_TABLE)                 
    ax = 0.0452                                                                                                                  
    lo, hi = 0.11, 0.43                                                                                           
    pan = math.radians(TWIN_LIMITS["pan"])
    angs = np.linspace(-pan, pan, 40)
    quads = []
    for r in (lo, hi):
        pts = [(ax + r * math.cos(t), r * math.sin(t)) for t in angs]
        quads += [_strip(p, q, 0.004) for p, q in zip(pts, pts[1:])]
    for t in (-pan, pan):
        quads.append(_strip((ax + lo * math.cos(t), lo * math.sin(t)), (ax + hi * math.cos(t), hi * math.sin(t)), 0.004))
    quads = [q for q in quads if q is not None]
    if quads:
        sc.add(np.array(quads), TWIN_WORKSPACE_COLOR)
    if target is not None:
        X, Y, Z = target
        sc.add(sphere(np.array([ax + X, Y, Z]) * S, 0.014 * S, 5, 8), TWIN_TARGET_COLOR)
        q = _strip((ax + X, Y), (ax + X, Y + 0.0001), 0.02, 0.002)
        if q is not None:
            sc.add(q[None, :, :], TWIN_TARGET_COLOR)                                                        
    if point is not None:                                                                                                             
        pp = np.array([ax + point[0], point[1], point[2]])
        sc.add(sphere(pp * S, 0.011 * S, 5, 8), (90, 230, 120) if near else (250, 215, 70))
        if tip is not None:
            tp = np.array([ax + tip[0], tip[1], tip[2]])
            for f in np.linspace(0.15, 0.85, 6):
                sc.add(sphere((tp + (pp - tp) * f) * S, 0.0035 * S, 3, 5), (230, 230, 240))
    if mesh is not None and mesh.parts:
        for frame, tri, color in mesh.parts:
            if frame in hot:
                color = (235, 70, 70)
            T = F[frame]
            v = ((tri.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]) @ M.T * S).reshape(-1, 3, 3)
            sc.add(np.concatenate([v, v[:, 2:3]], axis=1), color)                                                     
    else:
        P = [(F[i][:3, 3] @ M.T) * S for i in range(6)]
        hand = P[5] - P[4]
        tip = P[5] + hand / np.linalg.norm(hand) * (0.09 * S)
        sc.add(box_quads((0, 0, 0.012 * S), (0.07 * S, 0.07 * S, 0.014 * S)), TWIN_YELLOW)
        for a, b, w in ((P[1], P[2], 0.03), (P[2], P[3], 0.026), (P[3], P[4], 0.022), (P[4], P[5], 0.02), (P[5], tip, 0.016)):
            d = b - a
            n = np.linalg.norm(d)
            x = d / n
            ref = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
            y = np.cross(ref, x)
            y /= np.linalg.norm(y)
            R = np.stack([x, y, np.cross(x, y)], axis=1)
            sc.add(place(box_quads((0, 0, 0), (n / 2, w * S, w * S)), R, (a + b) / 2), TWIN_YELLOW)
        for p in P[1:5]:
            sc.add(sphere(p, 0.026 * S, 5, 8), TWIN_DARK)
    return sc.finish()


ROOM_X, ROOM_Y, ROOM_Z = 2.2, 2.2, 3.6
CENTER = np.array([0.0, 0.0, 1.5])
SHOULDER_Z, SHOULDER_HALF = 2.2, 0.42
LENGTHS = (0.90, 0.80, 0.30)                                                              


class View3D:
    def __init__(self, center=None, scale=118.0):
        self.azim, self.elev, self.scale = math.radians(-35), math.radians(22), scale
        self.center = CENTER if center is None else np.asarray(center, float)

    @property
    def matrix(self):
        return rot_x(self.elev) @ rot_z(self.azim)

    def points(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        q = (self.matrix @ (P - self.center).T).T
        return np.stack([R_3D.centerx + self.scale * q[:, 0], R_3D.centery - self.scale * q[:, 2] + 20], axis=1), q[:, 1]

    def pt(self, p):
        xy, d = self.points(p)
        return (int(xy[0, 0]), int(xy[0, 1])), d[0]


def twin_view():
    v = View3D(center=(1.0, 0.0, 0.6), scale=150.0)
    v.azim, v.elev = math.radians(-100), math.radians(32)
    return v


def draw_room(screen, view, font):
    x, y, z = ROOM_X, ROOM_Y, ROOM_Z
    c = lambda *a: np.array(a, float)
    faces = [("FLOOR", [c(-x, -y, 0), c(x, -y, 0), c(x, y, 0), c(-x, y, 0)], c(0, 0, 1), (70, 72, 82)),
             ("FRONT", [c(x, -y, 0), c(x, y, 0), c(x, y, z), c(x, -y, z)], c(-1, 0, 0), (70, 110, 190)),
             ("BACK", [c(-x, y, 0), c(-x, -y, 0), c(-x, -y, z), c(-x, y, z)], c(1, 0, 0), (150, 90, 175)),
             ("LEFT", [c(x, y, 0), c(-x, y, 0), c(-x, y, z), c(x, y, z)], c(0, -1, 0), (80, 160, 100)),
             ("RIGHT", [c(-x, -y, 0), c(x, -y, 0), c(x, -y, z), c(-x, -y, z)], c(0, 1, 0), (190, 130, 90))]
    M = view.matrix
    for name, quad, inward, col in faces:
        if name != "FLOOR" and (M @ inward)[1] > 0:                                                       
            continue
        n = 4
        for i in range(n):
            for j in range(n):
                p = lambda u, v: quad[0] + (quad[1] - quad[0]) * u + (quad[3] - quad[0]) * v
                poly = [view.pt(p(i / n, j / n))[0], view.pt(p((i + 1) / n, j / n))[0],
                        view.pt(p((i + 1) / n, (j + 1) / n))[0], view.pt(p(i / n, (j + 1) / n))[0]]
                f = 1.0 if (i + j) % 2 == 0 else 0.86
                pygame.draw.polygon(screen, tuple(int(k * f) for k in col), poly)
        mid = view.pt(sum(quad) / 4)[0]
        t = font.render(name, True, (235, 235, 240))
        screen.blit(t, (mid[0] - t.get_width() // 2, mid[1] - t.get_height() // 2))
                          
    o, f = c(0, 0, 0.02), c(0.9, 0, 0.02)
    pygame.draw.line(screen, (250, 250, 250), view.pt(o)[0], view.pt(f)[0], 3)
    t = font.render("forward", True, (250, 250, 250))
    screen.blit(t, (view.pt(f)[0][0] + 6, view.pt(f)[0][1] - 8))


def draw_cam_arm(screen, view, font, cam_v, origin, fresh):
    col = CAM_C if fresh else (110, 112, 122)
    pts = [origin.copy()]
    for vec, L in zip(cam_v, LENGTHS):
        pts.append(pts[-1] + L * vec)
    for a, b in zip(pts, pts[1:]):
        pygame.draw.line(screen, col, view.pt(a)[0], view.pt(b)[0], 4)
    for p in pts:
        pygame.draw.circle(screen, col, view.pt(p)[0], 6)
        pygame.draw.circle(screen, (15, 15, 15), view.pt(p)[0], 6, 2)
    t = font.render("white = camera", True, col)
    sp = view.pt(pts[-1] + np.array([0, 0, -0.2]))[0]
    screen.blit(t, (sp[0] - t.get_width() // 2, sp[1]))


def draw_plot(screen, font, rect, title, imu, cam, lo, hi):
    pygame.draw.rect(screen, (30, 33, 41), rect, border_radius=5)
    screen.blit(font.render(title, True, TEXT), (rect.x + 8, rect.y + 5))
    plot = pygame.Rect(rect.x + 34, rect.y + 28, rect.w - 44, rect.h - 40)
    for v in (lo, (lo + hi) / 2, hi):
        yy = plot.bottom - (v - lo) / (hi - lo) * plot.h
        pygame.draw.line(screen, (60, 64, 76), (plot.x, yy), (plot.right, yy))
        screen.blit(font.render(f"{v:.0f}", True, DIM), (rect.x + 4, yy - 7))
    for series, col in ((cam, CAM_C), (imu, IMU_C)):
        seg = []
        for i, v in enumerate(series):
            if v is None:
                if len(seg) > 1:
                    pygame.draw.lines(screen, col, False, seg, 2)
                seg = []
                continue
            x = plot.x + plot.w * i / max(1, len(series) - 1)
            seg.append((x, plot.bottom - (max(lo, min(hi, v)) - lo) / (hi - lo) * plot.h))
        if len(seg) > 1:
            pygame.draw.lines(screen, col, False, seg, 2)


def text(screen, font, s, pos, col=TEXT):
    screen.blit(font.render(s, True, col), pos)


                                                                              
def _real_arm_collides(q, cur=None):
    """Used by the real-arm bridge: a step is refused if it makes the arm hit itself, or touch the table somewhere it does not touch now."""
    hits, table = twin_collisions(q)
    if hits:
        return True
    if table:
        return not set(table) <= set(twin_collisions(cur)[1] if cur else [])
    return False


class App:
    HIST = 600                                                                   

    def __init__(self, reader, cam):
        self.reader, self.cam = reader, cam
        self.flip = np.ones(3)
        self.gmap_i = 0
        self.a_hang = [None, None, None]
        self.hang_buf = None
        self.views = {"human": View3D(), "twin": twin_view()}
        self.scene_mode = "human"                                                                       
        self.twin = TwinController()
        load_map(self.twin)
        self.practice = TargetPractice(self.twin)
        self.bridge = None
        if arm_bridge is not None:
            self.bridge = arm_bridge.ArmBridge(limits=TWIN_LIMITS, collide=_real_arm_collides, port=ARM_PORT)
        self.twin_mesh = TwinMesh()
        threading.Thread(target=self.twin_mesh.load, daemon=True).start()
        self.side = SIDE
        self.msg = ""
        self.msg_t = 0.0
        self.session = None
        self.session_msg = ""
        self.hist = {k: deque(maxlen=self.HIST) for k in ("ie", "ce", "ib", "cb", "is", "cs", "iw", "cw")}
        self.last_hist = 0.0
        self.last_row = 0.0
        self.arm = None
        self.v_imu = None
        self.drag = None
                               
        self.use_fusion = True
        self.mode = "tilt"
        self.d_limb = [np.array([0.0, 0.0, -1.0]) for _ in range(3)]                                         
        self.psi = [None, None, None]                                                                     
        self.twist = None                                                                                                        
        self.twist_axis = [None, None, None]                                                                              
        self.roll_ref = None                                                                                                                 
        self.roll_sign = -1.0                                                                                                                                                 
        self.roll = None
        self.trim = 0.0                                                                                                     
        self.cap = None                                                                                                  
        self.clock = time.time
        self.event = ""                                                                               
        self.msg_until = 0.0
        self.v_tilt = None
        self.v_fusion = None
        self.bias_ok = [False] * 3
        self.moving = [False] * 3
        self.gyro = np.zeros((3, 3))
        self.adc, self.grip = None, None
        self.grip_range = GRIP_ADC
        try:
            with open(IMU_CAL_FILE) as fh:
                g = json.load(fh).get("grip_adc")
            if g and len(g) == 2 and g[1] != g[0]:
                self.grip_range = (float(g[0]), float(g[1]))
        except (OSError, ValueError, AttributeError):
            pass
        self.load_cal()

    def load_cal(self):
        try:
            with open(CAL_FILE) as f:
                c = json.load(f)
            if c.get("flip") == [float(x) for x in self.flip]:
                self.d_limb = [np.array(d) for d in c["d_limb"]]
                self.trim = float(c["trim"])
                self.twist_axis = [None if a is None else np.array(a) for a in c.get("twist_axis", [None] * 3)]
                self.roll_sign = float(c.get("roll_sign", -1.0))
                for k in range(3):
                    if self.twist_axis[k] is not None:
                        self.d_limb[k] = self.twist_axis[k]
        except Exception:
            pass

    def save_cal(self):
        try:
            with open(CAL_FILE, "w") as f:
                json.dump({"flip": [float(x) for x in self.flip], "d_limb": [list(map(float, d)) for d in self.d_limb],
                           "trim": self.trim, "roll_sign": self.roll_sign,
                           "twist_axis": [None if a is None else [float(x) for x in a] for a in self.twist_axis]}, f)
        except Exception:
            pass

    def notice(self, s, secs=6.0):
        self.msg, self.msg_until = s, time.time() + secs
        self.event = s

                              
    def tilt_vectors(self, n, acc):
        """(upper, fore, hand) from gravity alone, or None if fewer than three IMUs report."""
        if n < 3:
            return None
        a = acc * self.flip                                                         
        out = []
        for k in (2, 1, 0):                                                            
            if np.linalg.norm(a[k]) < 0.3:
                return self.v_tilt
            out.append(limb_vector(a[k], MOUNT))
        return out

    @property
    def view(self):
        return self.views[self.scene_mode]

    def heading_ready(self):
        return all(p is not None for p in self.psi)

    def fusion_vectors(self, Rs):
        """(upper, fore, hand) from the orientation filters, in body axes, once H has set the heading."""
        if not self.heading_ready() or any(R is None for R in Rs[:3]):
            return None
        out = []
        for k in (2, 1, 0):
            out.append(rot_z(self.psi[k] + self.trim) @ (Rs[k] @ self.d_limb[k]))
        return out

    def twist_step(self, Rs):
        """Key Y: for 4 s collect the filters' rotation. The axis the sensors turn about when you roll your forearm is the limb's
        real roll axis, which the hanging-gravity guess from H gets wrong by 15-50 deg (session 20261217_174604: a pure hand roll
        moved the 'forearm' 40 deg and the whole twin arm with it)."""
        if self.twist is None:
            return
        t0, buf = self.twist
        if any(R is None for R in Rs[:3]):
            self.twist = None
            return
        buf.append([R.copy() for R in Rs[:3]])
        if self.clock() - t0 < 4.0:
            return
        self.twist = None
        out = []
        for k, name in ((0, "hand"), (1, "forearm")):
            C, tot = np.zeros((3, 3)), 0.0
            for A, B in zip(buf[:-1], buf[1:]):
                D = A[k].T @ B[k]
                w = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / 2.0                                  
                C += np.outer(w, w)
                tot += np.linalg.norm(w)
            ev, V = np.linalg.eigh(C)
            ax = V[:, -1]
            ratio = ev[-1] / max(ev[-2], 1e-12)
            if math.degrees(tot) < 120 or ratio < 4:
                out.append(f"{name} FAILED (turned {math.degrees(tot):.0f} deg, one-axis ratio {ratio:.0f}: roll more, only roll)")
                continue
            if ax @ self.d_limb[k] < 0:
                ax = -ax
            moved = math.degrees(math.acos(max(-1.0, min(1.0, float(ax @ self.d_limb[k])))))
            self.twist_axis[k] = ax / np.linalg.norm(ax)
            self.d_limb[k] = self.twist_axis[k].copy()
            out.append(f"{name} axis moved {moved:.0f} deg")
        self.save_cal()
        self.notice("twist cal: " + "; ".join(out) + ".  Now press F (arm forward, level) to re-align.", 25)

    def hand_roll(self, Rs):
        """Twist of the hand sensor about its own limb axis, in degrees, relative to the pose stored by F (or H). The reference
        turns the stored orientation by the smallest swing that carries the limb axis to where it is now, so only the twist
        is left (a bend of the wrist or arm does not count)."""
        R = Rs[0]
        if self.roll_ref is None or R is None:
            return None
        d = self.d_limb[0]
        L = R @ d
        Rrel = (swing(self.roll_ref[1], L) @ self.roll_ref[0]).T @ R
        e = np.eye(3)[int(np.argmin(np.abs(d)))]
        e = e - (e @ d) * d
        e = e / np.linalg.norm(e)
        e2 = Rrel @ e
        return self.roll_sign * math.degrees(math.atan2(float(d @ np.cross(e, e2)), float(e @ e2)))

    def swing_of(self, v):
        return math.atan2(v[1], v[0])

    def capture_step(self, n, acc, Rs):
        """Collect about 1 s of still samples for H (arm hanging) or F (arm straight forward and level)."""
        if self.cap is None:
            return
        kind, buf, t0 = self.cap
        if n < 3 or any(R is None for R in Rs[:3]):
            self.cap = None
            self.notice(f"{kind} needs all three IMUs sending data", 30)
            return
        buf.append(((acc * self.flip).copy(), [R.copy() for R in Rs[:3]]))
        if self.clock() - t0 < 1.0 or len(buf) < 12:
            return
        self.cap = None
        A = np.array([b[0] for b in buf])
        use = [0, 1, 2]                                                                                                        
        sd = A[:, use].std(axis=0).max()
        mags = np.linalg.norm(A.mean(axis=0), axis=1)
        bad = [k for k in use if abs(mags[k] - 1) > 0.25]
        if sd > 0.06 or bad:
            why = f"moved {sd:.2f} g" if sd > 0.06 else ", ".join(f"{NAMES[k].split()[0]} {NAMES[k].split()[1]} reads {mags[k]:.2f} g" for k in bad)
            self.notice(f"{kind} failed ({why}, should be 1.00 when still): press {kind} again", 30)
            return
        Rm = buf[-1][1]
        if kind == "H":
                                                                                                      
                                                                                                              
            for k in range(3):
                a = A.mean(axis=0)[k]
                self.reader.filters[k].q = mat_to_quat(swing(a / np.linalg.norm(a), UP))
            Rm = [f.matrix() for f in self.reader.filters]
            off = []
            for k in range(3):
                d = -A.mean(axis=0)[k]
                self.d_limb[k] = d / np.linalg.norm(d)
                if self.twist_axis[k] is not None:                                                                               
                    gap = math.degrees(math.acos(max(-1.0, min(1.0, float(self.d_limb[k] @ self.twist_axis[k])))))
                    if gap > 30:
                        off.append(f"{NAMES[k].split()[0]} {NAMES[k].split()[1]} {gap:.0f}")
                    self.d_limb[k] = self.twist_axis[k].copy()
                x = np.array([1.0, 0.0, 0.0])
                x = x - (x @ self.d_limb[k]) * self.d_limb[k]
                w = Rm[k] @ (x / np.linalg.norm(x))
                self.psi[k] = math.pi / 2 - math.atan2(w[1], w[0])                                                 
            self.roll_ref = (Rm[0].copy(), Rm[0] @ self.d_limb[0])
            self.save_cal()
            self.notice("hang pose stored: heading set. Now move." if not off else
                        "hang pose stored, BUT gravity is " + ", ".join(off) + " deg off the measured roll axis: the arm was not hanging straight and still. Press H again.", 20)
        else:
            if not self.heading_ready():
                self.notice("press H first (arm hanging)", 15)
                return
            v = self.fusion_vectors(Rm + [None] * 0)
            up = v[0]
            if angle_between(up, DOWN) < 60 or angle_between(up, DOWN) > 120:
                self.notice("F failed: hold the arm level, straight forward, then press F", 30)
                return
            ec = angle_between(self.cam_v[0], DOWN) if self.cam_v is not None else 0
            if F_MATCHES_CAMERA and self.cam_fresh and 50 < ec < 130:
                                                                                                                       
                                                                                                     
                d = self.swing_of(self.cam_v[0]) - self.swing_of(up)
                self.trim += (d + math.pi) % (2 * math.pi) - math.pi
                self.f_note = "F camera-matched"
                self.notice("forward pose stored: heading matched to the camera")
            else:
                self.trim -= self.swing_of(up)
                self.f_note = "F assumed forward"
                self.notice("forward pose stored (assumed exactly forward). Then raise the arm straight SIDEWAYS and press K (camera sees sideways best)")
                                                                                                                                 
                                                                                                                                 
                                                                                                                                
                                                          
            done, v = [], self.fusion_vectors(Rm)
            for i, k, name in ((1, 1, "forearm"), (2, 0, "hand")):
                if 45 < angle_between(v[i], DOWN) < 135:
                    d = (self.swing_of(v[i - 1]) - self.swing_of(v[i]) + math.pi) % (2 * math.pi) - math.pi
                    self.psi[k] += d
                    v = self.fusion_vectors(Rm)
                    done.append(f"{name} {math.degrees(d):+.0f}")
                else:
                    done.append(f"{name} NOT level: straighten the arm, press F again")
            self.notice(self.msg + "; aligned " + ", ".join(done) + " deg", 20)
            self.roll_ref = (Rm[0].copy(), Rm[0] @ self.d_limb[0])                                                              
            self.save_cal()

    def key(self, ev):
        k = ev.key
        if k == pygame.K_TAB:
            self.scene_mode = "twin" if self.scene_mode == "human" else "human"
            return True
        if k == pygame.K_b and self.bridge is not None:
            self.notice(self.bridge.set_mode({"off": "mirror", "mirror": "armed", "armed": "off"}[self.bridge.mode]))
            if self.bridge.mode in ("mirror", "armed"):
                self.scene_mode = "twin"
            return True
        if k == pygame.K_e and self.bridge is not None:
            self.bridge.emergency()
            self.notice("REAL ARM TORQUE OFF")
            return True
        if k == pygame.K_v and self.bridge is not None:
            self.notice(f"real arm speed {self.bridge.cycle_level():.0f} deg/s")
            return True
        if k in (pygame.K_COMMA, pygame.K_PERIOD):
            g = self.twin.shoulder_gain + (0.1 if k == pygame.K_PERIOD else -0.1)
            self.twin.shoulder_gain = round(max(0.8, min(2.0, g)), 2)
            self.notice(f"shoulder sensitivity x{self.twin.shoulder_gain:.1f}")
            return True
        if k == pygame.K_p:
            if self.practice.state in ("running", "pause"):
                self.practice.stop()
                self.notice("target practice stopped")
            else:
                self.scene_mode = "twin"
                self.practice.start()
                self.notice(self.practice.msg or "target practice: touch each point with the gripper tip and hold it still")
            return True
        if k == pygame.K_o and self.practice.state == "done":
            self.practice.apply_fit()
            self.notice(self.practice.msg)
            return True
        if k == pygame.K_l:
            self.twin.limits_on = not self.twin.limits_on
            return True
        if k == pygame.K_F11:
            pygame.display.toggle_fullscreen()
            return True
        if k == pygame.K_ESCAPE:
            return False
        if k in (pygame.K_1, pygame.K_2, pygame.K_3):
            self.flip[k - pygame.K_1] *= -1
            self.reader.flip = self.flip.copy()
            self.psi = [None, None, None]
            self.notice(f"axis {'xyz'[k - pygame.K_1]} flipped: press H again")
        elif k == pygame.K_4:
            self.flip *= -1
            self.reader.flip = self.flip.copy()
            self.psi = [None, None, None]
            self.notice("all three axes flipped: press H again")
        elif k == pygame.K_h:
            self.cap = ["H", [], self.clock()]
            self.notice("hold the arm hanging and still for 1 s ...")
        elif k == pygame.K_f:
            self.cap = ["F", [], self.clock()]
            self.notice("hold the arm, forearm and hand straight forward and level for 1 s ...")
        elif k == pygame.K_g:
            self.gmap_i = (self.gmap_i + 1) % len(GYRO_MAPS)
            self.reader.gmap = GYRO_MAPS[self.gmap_i][1].copy()
            self.psi = [None, None, None]
            self.notice(f"gyro map {self.gmap_i + 1}/{len(GYRO_MAPS)}: {GYRO_MAPS[self.gmap_i][0]}. Press H again", 20)
        elif k == pygame.K_t:
            self.use_fusion = not self.use_fusion
            self.notice("gyro fusion" if self.use_fusion else "gravity only (tilt)")
        elif k in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET):
            self.trim += math.radians(5 if k == pygame.K_RIGHTBRACKET else -5)
            self.save_cal()
            self.notice(f"heading trim {math.degrees(self.trim):+.0f} deg")
        elif k == pygame.K_y:
            self.twist = [self.clock(), []]
            self.notice("TWIST CAL: elbow bent, forearm forward, roll the forearm and hand palm-down <-> palm-sideways for 4 s ...", 6)
        elif k == pygame.K_j:
            self.roll_sign *= -1
            self.save_cal()
            self.notice("gripper twist direction: default" if self.roll_sign < 0 else "gripper twist direction: reversed")
        elif k == pygame.K_k:
            self.snap_to_camera()
        elif k == pygame.K_SPACE:
            self.toggle_session()
        elif k == pygame.K_s:
            self.side = "left" if self.side == "right" else "right"
            self.cam.side = self.side
            self.cam.vec = None
        elif k == pygame.K_x:
            self.cam.flip_forward = not self.cam.flip_forward
            self.cam.vec = None
            self.notice("camera forward flipped")
        elif k == pygame.K_m:
            self.cam.mirror = not self.cam.mirror
        elif k == pygame.K_r:
            self.views = {"human": View3D(), "twin": twin_view()}
        return True

    def snap_to_camera(self):
        """Turn the heading so the upper-arm swing matches the camera's right now (arm must be raised, camera tracking)."""
        if self.v_fusion is None or not self.cam_fresh:
            self.notice("K needs H done and the camera tracking")
            return
        e_i, e_c = angle_between(self.v_fusion[0], DOWN), angle_between(self.cam_v[0], DOWN)
        if not (30 < e_i < 150 and 30 < e_c < 150):
            self.notice("K: raise the upper arm at least 30 deg first")
            return
        d = self.swing_of(self.cam_v[0]) - self.swing_of(self.v_fusion[0])
        self.trim += (d + math.pi) % (2 * math.pi) - math.pi
        self.save_cal()
        self.notice("heading snapped to the camera")

    def toggle_session(self):
        if self.session is None:
            self.session = Session()
            self.reader.raw_writer = self.session.raw_w
            self.cam.rec_path = self.session.video_path
            self.session_msg = ""
            flips = "".join(a for a, f in zip("xyz", self.flip) if f < 0) or "none"
            cal = (f"H {'set' if self.heading_ready() else 'NOT set'}, trim {math.degrees(self.trim):+.0f} deg, "
                   f"{getattr(self, 'f_note', 'F not pressed since this program started')}")
            self.notice(f"recording... SPACE to stop   [gyro map {self.gmap_i + 1}, axis flips: {flips}; {cal}]")
        else:
            s, self.session = self.session, None
            self.reader.raw_writer = None
            self.cam.rec_path = None
            self.session_msg = s.close()
            self.notice("saved " + os.path.basename(s.csv_path))

                  
    def update(self):
        n, acc, rate, last_rx, imsg = self.reader.snapshot()
        self.n, self.acc, self.rate, self.last_rx, self.imsg = n, acc, rate, last_rx, imsg
        Rs, self.gyro, self.bias_ok, self.moving = self.reader.fusion_snapshot()
        self.capture_step(n, acc, Rs)
        self.twist_step(Rs)
        self.roll = self.hand_roll(Rs)
        self.adc = getattr(self.reader, "adc", None)
        lo, hi = self.grip_range
        self.grip = None if self.adc is None else max(0.0, min(1.0, (self.adc - lo) / (hi - lo)))
        self.v_tilt = self.tilt_vectors(n, acc)
        self.v_fusion = self.fusion_vectors(Rs)
        self.mode = "fusion" if (self.use_fusion and self.v_fusion is not None) else "tilt"
        self.v_imu = self.v_fusion if self.mode == "fusion" else self.v_tilt
        if self.v_imu is not None:
            br = self.bridge
            if br is not None and br.mode == "mirror" and br.present:
                self.twin.mirror(br.present)                                              
            else:
                self.twin.step(self.v_imu, roll=self.roll)
                self.practice.update()
        if self.bridge is not None and self.bridge.mode != "off":
            keys = pygame.key.get_pressed()
            self.bridge.update(self.twin.q if self.twin.ready else None, keys[pygame.K_RETURN] or keys[pygame.K_KP_ENTER])
        self.cam_v, self.cam_t, self.cam_frame, self.cam_status, self.cam_fps = self.cam.snapshot()
        self.cam_age = time.time() - self.cam_t if self.cam_v is not None else None
        self.cam_fresh = self.cam_v is not None and self.cam_age < 0.5
        now = time.time()
        if now - self.last_hist >= 1 / 30:
            self.last_hist = now
            ia = angles_of(self.v_imu) if self.v_imu is not None else None
            ca = angles_of(self.cam_v) if self.cam_fresh else None
            for key, name in (("e", "elev"), ("b", "elbow"), ("s", "swing"), ("w", "wrist")):
                self.hist["i" + key].append(ia[name] if ia else None)
                self.hist["c" + key].append(ca[name] if ca else None)
            if self.session is not None and self.v_imu is not None:
                self.session.add(acc * 1.0, self.gyro, self.v_imu, self.cam_v if self.cam_fresh else None, self.cam_age or 0.0,
                                 self.mode, self.v_tilt, self.v_fusion, self.event, self.twin.log_row() + self.practice.log_row() + (self.bridge.log_row() if self.bridge is not None else [""] * RB_LEN) +
                                 ([round(self.adc, 1), round(self.grip, 3)] if self.grip is not None else [""] * len(GRIP_HEAD)))
                self.event = ""

    def draw(self, screen, fonts):
        font, small = fonts
        screen.fill((24, 26, 32))
        self.draw_camera(screen, font, small)
        self.draw_imu_panel(screen, font, small)
        self.draw_help(screen, font, small)
        self.draw_3d(screen, font, small)
        self.draw_plots(screen, font, small)

    def draw_camera(self, screen, font, small):
        pygame.draw.rect(screen, (14, 15, 19), R_CAM, border_radius=5)
        if self.cam_frame is not None:
            h, w = self.cam_frame.shape[:2]
            s = min(R_CAM.w / w, R_CAM.h / h)
            surf = pygame.image.frombuffer(self.cam_frame.tobytes(), (w, h), "RGB")
            surf = pygame.transform.smoothscale(surf, (int(w * s), int(h * s)))
            screen.blit(surf, (R_CAM.x + (R_CAM.w - surf.get_width()) // 2, R_CAM.y + (R_CAM.h - surf.get_height()) // 2))
        text(screen, small, f"camera: {self.cam_status}   {self.cam_fps:.0f} fps", (R_CAM.x + 8, R_CAM.y + 6), WARN if self.cam_status != "tracking" else (110, 225, 140))

    def draw_imu_panel(self, screen, font, small):
        pygame.draw.rect(screen, (30, 33, 41), R_IMU, border_radius=5)
        text(screen, font, "IMU readings (g), straight from sensors", (R_IMU.x + 10, R_IMU.y + 8))
        text(screen, small, "x = left   y = behind you   z = up the arm",
             (R_IMU.x + 10, R_IMU.y + 32), DIM)
        flips = "".join(a for a, f in zip("xyz", self.flip) if f < 0)
        text(screen, small, f"axis flips applied: {flips or 'none'}", (R_IMU.x + 10, R_IMU.y + 50), DIM)
        y = R_IMU.y + 76
        for i in range(3):
            if i >= self.n:
                text(screen, small, NAMES[i] + "   no data", (R_IMU.x + 10, y), DIM)
                y += 70
                continue
            a = self.acc[i]
            text(screen, font, NAMES[i], (R_IMU.x + 10, y), COLORS[i])
            text(screen, small, f"|a| {np.linalg.norm(a):4.2f} g", (R_IMU.x + 330, y + 3), DIM)
            for j, ax in enumerate("xyz"):
                yy = y + 22 + j * 15
                text(screen, small, f"{ax} {a[j]:+6.3f}", (R_IMU.x + 14, yy), TEXT)
                cx = R_IMU.x + 230
                pygame.draw.line(screen, (70, 74, 88), (cx, yy + 2), (cx, yy + 12))
                w = int(max(-1.3, min(1.3, a[j])) / 1.3 * 120)
                pygame.draw.rect(screen, COLORS[i], (min(cx, cx + w), yy + 4, abs(w), 7))
            y += 70

    def draw_help(self, screen, font, small):
        pygame.draw.rect(screen, (30, 33, 41), R_HELP, border_radius=5)
        lines = [("SPACE record/stop   H hang   F forward", TEXT),
                 ("K snap cam  [ ] trim  T mode  Y twist-cal  J roll dir", TEXT),
                 ("1 2 3 4 flip axes   S side  X cam fwd  M mirror", DIM),
                 ("TAB human/twin  L limits  P 5-point practice  F11", TEXT),
                 ("B real arm (mirror/armed)  hold ENTER follow  E off", TEXT),
                 ("drag turn room  wheel zoom  R reset  ESC quit", DIM)]
        for i, (s, c) in enumerate(lines):
            text(screen, small, s, (R_HELP.x + 10, R_HELP.y + 8 + i * 17), c)
        msg = self.msg if time.time() < self.msg_until else ""
        if self.imsg:
            msg = self.imsg
        elif self.n and time.time() - self.last_rx > 1.0:
            msg = "no data for 1 s: is the ESP32 connected?"
        elif not self.n and not msg:
            msg = f"waiting for the ESP32 on {self.reader.port} ..."
        if msg:
            text(screen, small, msg, (R_HELP.x + 10, R_HELP.y + 100), WARN)
        if self.session is not None:
            text(screen, small, f"RECORDING  {time.time() - self.session.t0:5.1f} s", (R_HELP.x + 280, R_HELP.y + 120), (245, 245, 250))
        elif self.session_msg:
            for i, line in enumerate(wrap(self.session_msg, 62)[:2]):
                text(screen, small, line, (R_HELP.x + 10, R_HELP.y + 120 + i * 14), (110, 225, 140))

    def draw_3d(self, screen, font, small):
        screen.set_clip(R_3D)
        pygame.draw.rect(screen, (20, 22, 28), R_3D)
        draw_room(screen, self.view, small)
        self.draw_mode_button(screen, small)
        if self.scene_mode == "twin":
            self.draw_twin(screen, font, small)
            screen.set_clip(None)
            return
        origin = np.array([0.0, -SHOULDER_HALF if self.side == "right" else SHOULDER_HALF, SHOULDER_Z])
        if self.v_imu is not None:
            if self.arm is None:
                self.arm = HumanArm(LENGTHS)
            u, f, h = self.v_imu
            scene = self.arm.build(u, f, h, origin, mirror=(self.side == "left"))
            draw_scene(screen, scene, self.view.matrix, lambda P: self.view.points(P))
            for name, p in scene.labels:
                pos, _ = self.view.pt(p)
                t = small.render(name, True, (20, 20, 20))
                screen.blit(t, (pos[0] - t.get_width() // 2, pos[1] - t.get_height() // 2))
        else:
            text(screen, font, "waiting for three IMUs", (R_3D.x + 20, R_3D.y + 20), DIM)
        if self.cam_v is not None:
            draw_cam_arm(screen, self.view, small, self.cam_v, origin, self.cam_fresh)
        text(screen, small, self.status_line(), (R_3D.x + 10, R_3D.bottom - 20), DIM)
        if self.use_fusion and not self.heading_ready():
            text(screen, font, "STEP 1:  let the arm hang, hold still, press H", (R_3D.x + 20, R_3D.y + 16), WARN)
            if self.cap is not None:
                text(screen, font, "...hold still...", (R_3D.x + 20, R_3D.y + 42), WARN)
        screen.set_clip(None)

    def mode_button_rect(self):
        return pygame.Rect(R_3D.right - 250, R_3D.y + 8, 240, 26)

    def draw_mode_button(self, screen, small):
        r = self.mode_button_rect()
        pygame.draw.rect(screen, (44, 48, 60), r, border_radius=5)
        for i, (name, label) in enumerate((("human", "HUMAN ARM"), ("twin", "ROBOT TWIN"))):
            on = self.scene_mode == name
            half = pygame.Rect(r.x + i * 120, r.y, 120, r.h)
            if on:
                pygame.draw.rect(screen, (90, 150, 255), half, border_radius=5)
            t = small.render(label, True, (15, 15, 20) if on else DIM)
            screen.blit(t, (half.centerx - t.get_width() // 2, half.centery - t.get_height() // 2))
        text(screen, small, "TAB", (r.x - 34, r.y + 6), DIM)

    def draw_twin(self, screen, font, small):
        if self.v_imu is None or not self.twin.ready:
            text(screen, font, "waiting for three IMUs", (R_3D.x + 20, R_3D.y + 20), DIM)
            return
        tw = self.twin
        pr = self.practice
        pt = pr.point
        near = pr.dist is not None and pr.dist <= pr.SUCCESS_MM
        scene = build_twin(dict(tw.q, roll=tw.roll), self.twin_mesh if self.twin_mesh.parts else None, tw.target, tw.hot,
                           pt, tw.info.get("tip") if pt is not None else None, near,
                           jaw=0.5 if self.grip is None else 1.0 * self.grip)                                                                                            
        draw_scene(screen, scene, self.view.matrix, lambda Q: self.view.points(Q), outline=False)
        names = (("pan", "base turn  (sideways)"), ("lift", "shoulder lift"), ("elbow", "elbow"), ("wrist", "wrist"))
        x0, y0 = R_3D.x + 14, R_3D.y + 14
        panel = pygame.Surface((345, 302), pygame.SRCALPHA)
        panel.fill((20, 22, 28, 160))
        screen.blit(panel, (R_3D.x + 6, R_3D.y + 6))
        text(screen, font, "SO-ARM100 twin  -  simulation only", (x0, y0), TEXT)
        RED, ORANGE = (255, 110, 110), (255, 190, 80)
        for i, (k, label) in enumerate(names):
            y = y0 + 30 + i * 36
            lim = TWIN_LIMITS[k]
            v = tw.q[k]
            at = k in tw.at_limit and tw.limits_on
            col = ORANGE if at else TEXT
            text(screen, small, f"{label:22s}{v:+7.1f} deg   (limit +-{lim:.0f})", (x0, y), col)
            bar = pygame.Rect(x0, y + 18, 300, 8)                                                                         
            pygame.draw.rect(screen, (50, 54, 66), bar, border_radius=3)
            pygame.draw.line(screen, (120, 124, 140), (bar.centerx, bar.y - 2), (bar.centerx, bar.bottom + 2))
            for xl in (bar.x, bar.right):
                pygame.draw.line(screen, RED, (xl, bar.y - 3), (xl, bar.bottom + 3), 2)
            xx = bar.centerx + int(max(-1.0, min(1.0, v / lim)) * bar.w / 2)
            pygame.draw.circle(screen, ORANGE if at else (90, 170, 255), (xx, bar.centery), 6)
        y = y0 + 30 + 4 * 36
        text(screen, small, f"{'gripper twist (hand IMU)':24s}{tw.roll:+7.1f} deg", (x0, y - 8), (90, 170, 255))
        y += 14
        stat_col = RED if tw.status.startswith("BLOCKED") else (ORANGE if tw.status not in ("following", "on the table") else (110, 225, 140))
        text(screen, small, tw.status[:52], (x0, y), stat_col)
        tgt = tw.target
        text(screen, small, f"target {tgt[0] * 100:4.0f} fwd {tgt[1] * 100:+4.0f} left {tgt[2] * 100:3.0f} up (cm)   gripper off by {tw.info.get('err_mm', 0):.0f} mm",
             (x0, y + 18), DIM)
        if tw.table:
            text(screen, small, "touching the table: " + ", ".join(tw.table), (x0, y + 36), WARN)
        if not self.twin_mesh.ready:
            text(screen, small, "loading the STL model ...", (x0, y + 36), DIM)
        elif self.twin_mesh.error:
            text(screen, small, "STL files not found: drawing boxes (" + self.twin_mesh.error[:40] + ")", (x0, y + 36), WARN)
        if pr.state == "idle":
            text(screen, small, "P = target practice (5 points on the table)", (R_3D.right - 300, R_3D.y + 48), DIM)
        else:
            px, py = R_3D.right - 345, R_3D.y + 48
            panel = pygame.Surface((340, 120), pygame.SRCALPHA)
            panel.fill((20, 22, 28, 170))
            screen.blit(panel, (px - 6, py - 2))
            if pr.state == "done":
                text(screen, font, "practice finished", (px, py), TEXT)
                text(screen, small, pr.fit_text[:46], (px, py + 24), TEXT)
                if pr.fit:
                    text(screen, small, f"avg miss now {pr.fit['before']:.0f} mm, tuned {pr.fit['after']:.0f} mm", (px, py + 44), DIM)
                    text(screen, small, "O = apply tuned mapping   P = new run", (px, py + 64), WARN)
                text(screen, small, "saved in sessions/practice_*.csv", (px, py + 84), DIM)
            else:
                text(screen, font, f"point {pr.i + 1} of {pr.N}", (px, py), TEXT)
                d = pr.dist
                col = (110, 225, 140) if near else TEXT
                text(screen, small, f"tip {d:4.0f} mm away  (goal < {pr.SUCCESS_MM:.0f}, hold {pr.HOLD_S:.1f} s)" if d is not None else "...", (px, py + 24), col)
                if pr.state == "pause":
                    r = pr.results[-1]
                    text(screen, small, ("reached in %.1f s" % r["time_s"]) if r["ok"] else ("missed, closest %.0f mm" % r["min_mm"]), (px, py + 44), col)
                else:
                    text(screen, small, f"time {self.practice.clock() - pr.t_start:4.1f} s of {pr.TIMEOUT_S:.0f}   closest {pr.min_d:4.0f} mm", (px, py + 44), DIM)
                for j, r in enumerate(pr.results):
                    pygame.draw.circle(screen, (110, 225, 140) if r["ok"] else (255, 110, 110), (px + 8 + j * 22, py + 74), 7)
                text(screen, small, "P = stop", (px, py + 92), DIM)
        br = self.bridge
        if br is not None:
            col = (255, 110, 110) if br.fault else ((110, 225, 140) if br.mode == "armed" and br.engaged and br.go else TEXT)
            text(screen, small, f"REAL ARM [{br.mode.upper()}]  {br.fault or br.note}", (R_3D.x + 10, R_3D.bottom - 100), col)
            if br.present:
                text(screen, small, "real  " + "  ".join(f"{k} {br.present[k]:+6.1f}" for k in ("pan", "lift", "elbow", "wrist")) +
                     "      twin  " + "  ".join(f"{tw.q[k]:+6.1f}" for k in ("pan", "lift", "elbow", "wrist")), (R_3D.x + 10, R_3D.bottom - 84), DIM)
            text(screen, small, "B bridge off/mirror/armed   hold ENTER = follow   V speed   E torque off", (R_3D.x + 10, R_3D.bottom - 118), DIM)
        if self.grip is not None:
            text(screen, small, f"gripper (analog channel): ADC {self.adc:4.0f}  ->  {self.grip * 100:3.0f} % open", (R_3D.x + 10, R_3D.bottom - 134), TEXT)
        text(screen, small, f"shoulder sensitivity x{tw.shoulder_gain:.1f}   ( , less   . more )", (R_3D.x + 10, R_3D.bottom - 68), DIM)
        text(screen, small, f"L = servo limits: {'ON  (the real servos cannot go further)' if tw.limits_on else 'OFF (for comparison only)'}", (R_3D.x + 10, R_3D.bottom - 52), TEXT)
        text(screen, small, "yellow outline = table area the gripper can reach    blue dot = where your hand asks it to go", (R_3D.x + 10, R_3D.bottom - 36), DIM)
        text(screen, small, "limits: so100_calibration_reference.json (provisional)    speed cap "
             f"{TWIN_SPEED:.0f} deg/s    simplified collisions    no motor", (R_3D.x + 10, R_3D.bottom - 20), DIM)

    def status_line(self):
        if self.mode == "fusion":
            ok = all(self.bias_ok)
            return f"skin = IMUs, gyro fusion (map {self.gmap_i + 1}, G = next)" + ("" if ok else " (learning gyro offset: hold still)") + "     white = camera"
        if not self.heading_ready():
            return "gravity only: press H with the arm hanging to turn on the sideways direction"
        return "skin = IMUs, gravity only (T = fusion)     white = camera"

    def draw_plots(self, screen, font, small):
        w = R_PLOTS.w // 4
        specs = [("shoulder raise (deg)", "e", 0, 180), ("elbow bend (deg)", "b", 0, 150),
                 ("upper-arm swing (deg)", "s", -180, 180), ("wrist bend (deg)", "w", 0, 90)]
        for i, (title, key, lo, hi) in enumerate(specs):
            rect = pygame.Rect(R_PLOTS.x + i * w + 2, R_PLOTS.y, w - 4, R_PLOTS.h - 50)
            draw_plot(screen, small, rect, title, self.hist["i" + key], self.hist["c" + key], lo, hi)
            iv, cv = self.hist["i" + key][-1] if self.hist["i" + key] else None, self.hist["c" + key][-1] if self.hist["c" + key] else None
            s = f"IMU {iv:5.1f} cam {cv:5.1f} d {abs(iv - cv):4.1f}" if iv is not None and cv is not None else \
                (f"IMU {iv:5.1f}" if iv is not None else "")
            text(screen, small, s, (rect.x + 4, rect.bottom + 3), TEXT)
        text(screen, small, "blue = IMU     white = camera     (last 20 s)", (R_PLOTS.x + 6, R_PLOTS.bottom - 16), DIM)


def wrap(s, width):
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + [cur] if cur else lines


def main():
    global ARM_PORT
    argv = sys.argv[1:]
    if "--arm" in argv:
        i = argv.index("--arm")
        ARM_PORT = argv[i + 1] if i + 1 < len(argv) else None
        del argv[i:i + 2]
    port = next((a for a in argv if not a.lower().endswith(".json")), PORT)
    if serial is None:
        print("pyserial is missing: python -m pip install pyserial")
        sys.exit(1)
    reader = ImuReader(port, BAUD)
    reader.start()
    cam = CameraWorker()
    cam.start()
    pygame.init()
    screen = pygame.display.set_mode((W, H), pygame.SCALED | pygame.RESIZABLE)
    pygame.display.set_caption("IMU arm vs camera")
    fonts = (pygame.font.SysFont("consolas,dejavusansmono,couriernew", 17), pygame.font.SysFont("consolas,dejavusansmono,couriernew", 14))
    app = App(reader, cam)
    clock = pygame.time.Clock()
    run = True
    while run:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                run = False
            elif ev.type == pygame.KEYDOWN:
                run = app.key(ev) and run
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and app.mode_button_rect().collidepoint(ev.pos):
                app.scene_mode = "twin" if app.scene_mode == "human" else "human"
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and R_3D.collidepoint(ev.pos):
                app.drag = ev.pos
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                app.drag = None
            elif ev.type == pygame.MOUSEMOTION and app.drag is not None:
                dx, dy = ev.rel
                app.view.azim += dx * 0.008
                app.view.elev = max(-0.2, min(1.4, app.view.elev + dy * 0.008))
            elif ev.type == pygame.MOUSEWHEEL:
                app.view.scale = max(40, min(260, app.view.scale * (1.1 ** ev.y)))
        app.update()
        app.draw(screen, fonts)
        pygame.display.flip()
        clock.tick(60)
    if app.session is not None:
        app.toggle_session()
    if app.bridge is not None and app.bridge.mode != "off":
        print("real arm: leaving the bridge; torque is", "STILL ON (holding)" if app.bridge.engaged else "off")
        app.bridge.close()
    reader.running = cam.running = False
    pygame.quit()


if __name__ == "__main__":
    main()
