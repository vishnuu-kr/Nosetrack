import cv2
import mediapipe as mp
import pyautogui
from controller import FaceController

# Recommended: prevent failsafe from throwing when cursor hits corners
pyautogui.FAILSAFE = False

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,          # better lip/iris precision
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    mp_draw = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    controller = FaceController()

    try:
        while True:
            success, img = cap.read()
            if not success:
                break

            # Mirror view for natural control
            img = cv2.flip(img, 1)
            h, w = img.shape[:2]

            # Process frame
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(img_rgb)

            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]

                # Optional drawing overlays for debugging
                # Tessellation
                mp_draw.draw_landmarks(
                    img,
                    face_landmarks,
                    mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_styles.get_default_face_mesh_tesselation_style()
                )
                # Contours (includes lips/eyes/oval)
                mp_draw.draw_landmarks(
                    img,
                    face_landmarks,
                    mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_styles.get_default_face_mesh_contours_style()
                )

                # Update controller with current landmarks and frame size
                controller.face_landmarks = face_landmarks
                controller.frame_size = (w, h)

                # Cursor movement (also handles drag motion)
                controller.move_cursor_from_nose()

                # Mouth gestures: left/right/double/drag start/stop
                controller.detect_mouth_actions()

                # Eyebrow-based scrolling
                controller.detect_scroll()

                # Optional HUD: show metrics if available
                if controller.last_mouth_metric is not None:
                    cv2.putText(
                        img,
                        f"Mouth: {controller.last_mouth_metric:.3f}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0) if controller.mouth_open else (0, 0, 255),
                        2
                    )

            cv2.imshow('Face Tracker', img)
            # ESC to quit
            if cv2.waitKey(5) & 0xFF == 27:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
