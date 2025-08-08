import time
import pyautogui
import numpy as np

class FaceController:
    # Landmark indices for MediaPipe Face Mesh
    # Mouth inner-lip vertical distance
    UPPER_INNER_LIP = 13
    LOWER_INNER_LIP = 14
    # Nose tip controls cursor
    NOSE_TIP = 1
    # Eyebrow/eye pair for scroll metric (right side)
    RIGHT_EYEBROW = 70
    RIGHT_EYE_TOP = 159

    def __init__(self):
        self.face_landmarks = None
        self.frame_size = (0, 0)
        self.screen_w, self.screen_h = pyautogui.size()

        # Cursor smoothing (EMA)
        self.alpha = 0.3
        self.smoothed_x = None
        self.smoothed_y = None

        # Mouth state/metrics
        self.mouth_open = False
        self.last_mouth_metric = None

        # Thresholds (tune as needed)
        self.mouth_open_threshold = 0.06      # open → click edge trigger
        self.mouth_close_threshold = 0.04     # close → reset
        self.mouth_drag_threshold = 0.085     # sustained open → drag
        self.drag_min_hold_ms = 250           # hold open this long to start drag
        self.mouth_right_click_threshold = 0.12  # very wide open → right-click

        # Double-click timing
        self.last_click_time = 0.0
        self.double_click_window_ms = 350

        # Drag state
        self.dragging = False
        self.mouth_open_start_time = None

        # Click cooldown to avoid rapid repeats
        self.clicked_recently = 0
        self.click_cooldown_frames = 6

        # Scroll via eyebrow metric
        self.last_brow_metric = None
        self.scroll_cooldown_frames = 0
        self.scroll_cooldown = 2
        self.scroll_amount = 120
        self.brow_up_threshold = 0.055
        self.brow_down_threshold = 0.040

    def _lm_xy(self, idx):
        lm = self.face_landmarks.landmark[idx]
        return lm.x, lm.y

    def _normalized_to_screen(self, x_norm, y_norm):
        x = np.clip(x_norm, 0.0, 1.0) * (self.screen_w - 1)
        y = np.clip(y_norm, 0.0, 1.0) * (self.screen_h - 1)
        return x, y

    def _smooth(self, x, y):
        if self.smoothed_x is None:
            self.smoothed_x, self.smoothed_y = x, y
        else:
            self.smoothed_x = self.alpha * x + (1 - self.alpha) * self.smoothed_x
            self.smoothed_y = self.alpha * y + (1 - self.alpha) * self.smoothed_y
        return self.smoothed_x, self.smoothed_y

    def move_cursor_from_nose(self):
        if self.face_landmarks is None:
            return
        x_n, y_n = self._lm_xy(self.NOSE_TIP)
        scr_x, scr_y = self._normalized_to_screen(x_n, y_n)
        sx, sy = self._smooth(scr_x, scr_y)

        if self.dragging:
            # Keep left button down while dragging and move smoothly
            pyautogui.dragTo(sx, sy, duration=0.0, button='left')
        else:
            pyautogui.moveTo(sx, sy)

        if self.clicked_recently > 0:
            self.clicked_recently -= 1
        if self.scroll_cooldown_frames > 0:
            self.scroll_cooldown_frames -= 1

    def _face_height(self):
        ys = [lm.y for lm in self.face_landmarks.landmark]
        return (max(ys) - min(ys)) + 1e-6

    def _mouth_metric(self):
        ux, uy = self._lm_xy(self.UPPER_INNER_LIP)
        lx, ly = self._lm_xy(self.LOWER_INNER_LIP)
        return abs(ly - uy) / self._face_height()

    def _brow_metric(self):
        # Eyebrow height relative to eye: larger → eyebrow raised
        bx, by = self._lm_xy(self.RIGHT_EYEBROW)
        ex, ey = self._lm_xy(self.RIGHT_EYE_TOP)
        return abs(ey - by) / self._face_height()

    def detect_mouth_actions(self):
        if self.face_landmarks is None:
            return

        metric = self._mouth_metric()
        self.last_mouth_metric = metric
        now = time.time() * 1000.0  # ms

        # Base open/close tracking with hysteresis
        if self.mouth_open:
            if metric <= self.mouth_close_threshold:
                self.mouth_open = False
                self.mouth_open_start_time = None
                if self.dragging:
                    pyautogui.mouseUp(button='left')
                    self.dragging = False
        else:
            if metric >= self.mouth_open_threshold:
                self.mouth_open = True
                self.mouth_open_start_time = now

        if not self.mouth_open:
            return

        # Right-click when very wide open
        if metric >= self.mouth_right_click_threshold and not self.dragging:
            if self.clicked_recently == 0:
                pyautogui.click(button='right')
                self._register_click(now)
                return

        # Start drag on sustained wider open
        if metric >= self.mouth_drag_threshold and not self.dragging:
            if self.mouth_open_start_time and (now - self.mouth_open_start_time) >= self.drag_min_hold_ms:
                pyautogui.mouseDown(button='left')
                self.dragging = True
                return

        # Single/Double left-click on edge; only once per open-close cycle
        if not self.dragging and self.clicked_recently == 0:
            if (now - self.last_click_time) <= self.double_click_window_ms:
                pyautogui.doubleClick()
                self._register_click(now)
            else:
                pyautogui.click()
                self._register_click(now)

    def _register_click(self, now_ms):
        self.last_click_time = now_ms
        self.clicked_recently = self.click_cooldown_frames

    def detect_scroll(self):
        if self.face_landmarks is None:
            return
        bm = self._brow_metric()
        self.last_brow_metric = bm

        if self.scroll_cooldown_frames > 0:
            return

        if bm >= self.brow_up_threshold:
            pyautogui.scroll(self.scroll_amount)
            self.scroll_cooldown_frames = self.scroll_cooldown
        elif bm <= self.brow_down_threshold:
            pyautogui.scroll(-self.scroll_amount)
            self.scroll_cooldown_frames = self.scroll_cooldown
