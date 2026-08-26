import tkinter as tk
import subprocess
import sys
from tkinter import filedialog, messagebox
from pathlib import Path
import cv2
import json
import math
import os
import numpy as np
from PIL import Image, ImageTk


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CUSTOMER_FILE = BASE_DIR / "customer_ui.py"


def open_customer_page():
    try:
        if not CUSTOMER_FILE.exists():
            messagebox.showerror(
                "Customer Page",
                f"Could not find customer_ui.py at:\n{CUSTOMER_FILE}"
            )
            return

        subprocess.Popen(
            [sys.executable, str(CUSTOMER_FILE)],
            cwd=str(BASE_DIR)
        )
    except Exception as exc:
        messagebox.showerror(
            "Customer Page",
            f"Could not open the Customer page.\n\n{exc}"
        )



LOGIN_FILE = BASE_DIR / "login.py"


def back_to_login():
    try:
        if not LOGIN_FILE.exists():
            messagebox.showerror(
                "Login",
                f"Could not find login.py at:\n{LOGIN_FILE}"
            )
            return
        subprocess.Popen(
            [sys.executable, str(LOGIN_FILE)],
            cwd=str(BASE_DIR)
        )
        root.destroy()
    except Exception as exc:
        messagebox.showerror(
            "Login",
            f"Could not open the login page.\n\n{exc}"
        )




# ============================================================
# COMPANY LOGO
# Saatvik_Solutions_Logo.png must be in the same folder
# as this Python file.
# ============================================================

LOGO_PATH = BASE_DIR / "Saatvik_Solutions_Logo.png"


def load_company_logo(parent, width=170, height=56):
    if not LOGO_PATH.exists():
        raise FileNotFoundError(
            f"Company logo not found:\n{LOGO_PATH}"
        )

    logo_image = Image.open(LOGO_PATH).convert("RGBA")
    logo_image.thumbnail(
        (width, height),
        Image.Resampling.LANCZOS
    )

    logo_photo = ImageTk.PhotoImage(logo_image)

    logo_label = tk.Label(
        parent,
        image=logo_photo,
        bg="#16212b",
        bd=0,
        highlightthickness=0
    )

    # IMPORTANT: keep a reference alive
    logo_label.image = logo_photo

    return logo_label

DATA_DIR = BASE_DIR / "data"
MASTER_DIR = DATA_DIR / "master"
MODEL_DIR = DATA_DIR / "model"
CONFIG_DIR = DATA_DIR / "config"

# Create required folders automatically
MASTER_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)



# ============================================================
# ROI EDITOR
# ============================================================

master_image = None
master_image_path = None

roi_type = "Rectangle"

roi_confirmed = False

# Developer matching settings
matching_threshold = 0.80
matching_score = 0.60
angle_tolerance = 45.0

# Rectangle
rect_start = None
rect_end = None
rect_action = None
rect_last = None

# Circle
circle_center = None
circle_radius = 0
circle_action = None
circle_last = None

# Polygon
polygon_points = []
polygon_finished = False
polygon_drag_index = None

# View
zoom = 1.0
pan_x = 0.0
pan_y = 0.0
pan_start = None

MIN_ZOOM = 0.15
MAX_ZOOM = 6.0
ZOOM_FACTOR = 1.15
HANDLE_RADIUS = 10


def image_to_canvas(pt):
    x, y = pt
    return (
        x * zoom + pan_x,
        y * zoom + pan_y
    )


def canvas_to_image(x, y):
    if master_image is None:
        return None

    ix = (x - pan_x) / zoom
    iy = (y - pan_y) / zoom

    h, w = master_image.shape[:2]
    ix = max(0, min(w - 1, ix))
    iy = max(0, min(h - 1, iy))

    return (ix, iy)


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def clear_roi_data():
    global rect_start, rect_end, rect_action, rect_last
    global circle_center, circle_radius, circle_action, circle_last
    global polygon_points, polygon_finished, polygon_drag_index
    global roi_confirmed

    rect_start = None
    rect_end = None
    rect_action = None
    rect_last = None

    circle_center = None
    circle_radius = 0
    circle_action = None
    circle_last = None

    polygon_points = []
    polygon_finished = False
    polygon_drag_index = None

    roi_confirmed = False


def fit_image_to_canvas():
    global zoom, pan_x, pan_y

    if master_image is None:
        return

    image_canvas.update_idletasks()

    h, w = master_image.shape[:2]
    cw = max(100, image_canvas.winfo_width())
    ch = max(100, image_canvas.winfo_height())

    zoom = min(cw / float(w), ch / float(h))
    zoom = max(MIN_ZOOM, min(MAX_ZOOM, zoom))

    pan_x = (cw - w * zoom) / 2
    pan_y = (ch - h * zoom) / 2

    redraw_canvas()


def redraw_canvas():
    global zoom
    """Render the master image reliably inside the ROI canvas."""
    image_canvas.delete("all")

    if master_image is None:
        image_canvas.create_text(
            max(1, image_canvas.winfo_width() // 2),
            max(1, image_canvas.winfo_height() // 2),
            text="No Master Image Loaded",
            fill="#65717d",
            font=("Arial", 14)
        )
        return

    h, w = master_image.shape[:2]

    # Safety fallback if the canvas has not been laid out yet.
    cw = max(100, image_canvas.winfo_width())
    ch = max(100, image_canvas.winfo_height())

    # Keep the complete image visible when first loaded.
    if zoom <= 0:
        zoom = min(cw / w, ch / h)

    new_w = max(1, round(w * zoom))
    new_h = max(1, round(h * zoom))

    interpolation = cv2.INTER_AREA if zoom < 1 else cv2.INTER_LINEAR

    resized = cv2.resize(
        master_image,
        (new_w, new_h),
        interpolation=interpolation
    )

    # OpenCV BGR -> RGB -> PIL -> Tkinter.
    resized_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(resized_rgb)

    # Keep this reference alive for the lifetime of the UI.
    image_canvas._master_photo = ImageTk.PhotoImage(pil_image)

    # Put image in the canvas.
    image_canvas.create_image(
        int(pan_x),
        int(pan_y),
        anchor="nw",
        image=image_canvas._master_photo,
        tags="master_image"
    )

    # ROI is drawn after the image so it stays visible on top.
    draw_roi()

    # Keep canvas large enough for the current image.
    image_canvas.configure(
        scrollregion=(
            min(0, pan_x),
            min(0, pan_y),
            max(cw, pan_x + new_w),
            max(ch, pan_y + new_h)
        )
    )


def draw_handle(x, y):
    image_canvas.create_oval(
        x - HANDLE_RADIUS,
        y - HANDLE_RADIUS,
        x + HANDLE_RADIUS,
        y + HANDLE_RADIUS,
        fill="#00d96b",
        outline="white",
        width=2,
        tags="roi"
    )


def draw_roi():
    if master_image is None:
        return

    if roi_type == "Rectangle" and rect_start and rect_end:
        x1, y1 = image_to_canvas(rect_start)
        x2, y2 = image_to_canvas(rect_end)

        image_canvas.create_rectangle(
            x1, y1, x2, y2,
            outline="#00ff66",
            width=3,
            tags="roi"
        )
        draw_handle(x1, y1)
        draw_handle(x2, y2)

    elif roi_type == "Circle" and circle_center and circle_radius > 0:
        cx, cy = image_to_canvas(circle_center)
        r = circle_radius * zoom

        image_canvas.create_oval(
            cx - r, cy - r,
            cx + r, cy + r,
            outline="#00ff66",
            width=3,
            tags="roi"
        )

        draw_handle(cx, cy)
        draw_handle(cx + r, cy)

    elif roi_type == "Polygon" and polygon_points:
        canvas_points = [
            image_to_canvas(p) for p in polygon_points
        ]

        if len(canvas_points) >= 2:
            coords = []
            for x, y in canvas_points:
                coords.extend((x, y))

            if polygon_finished and len(canvas_points) >= 3:
                image_canvas.create_polygon(
                    coords,
                    outline="#00ff66",
                    fill="",
                    width=3,
                    tags="roi"
                )
            else:
                image_canvas.create_line(
                    coords,
                    fill="#00ff66",
                    width=3,
                    tags="roi"
                )

        for x, y in canvas_points:
            draw_handle(x, y)


def redraw_roi_overlay():
    """
    Update only the ROI graphics.

    The master image PhotoImage is deliberately left untouched while the
    user is drawing/moving/resizing an ROI. This prevents image flicker,
    jumping and repeated image resampling during mouse motion.
    """
    if master_image is None:
        return

    image_canvas.delete("roi")
    draw_roi()


def select_roi_type(value):
    global roi_type, polygon_finished, polygon_drag_index

    roi_type = value
    polygon_finished = False
    polygon_drag_index = None
    status_label.config(
        text=f"{value} ROI selected. Draw or edit it on the image."
    )
    redraw_canvas()


def roi_press(event):
    global rect_start, rect_end, rect_action, rect_last
    global circle_center, circle_radius, circle_action, circle_last
    global polygon_points, polygon_finished, polygon_drag_index
    global pan_start

    if master_image is None:
        return

    # Middle mouse = pan
    if event.num == 2:
        pan_start = (event.x, event.y)
        return

    point = canvas_to_image(event.x, event.y)
    if point is None:
        return

    if roi_type == "Rectangle":
        if rect_start and rect_end:
            if distance(point, rect_start) < HANDLE_RADIUS / zoom:
                rect_action = "resize_start"
                return

            if distance(point, rect_end) < HANDLE_RADIUS / zoom:
                rect_action = "resize_end"
                return

            x1, y1 = rect_start
            x2, y2 = rect_end

            if (
                min(x1, x2) <= point[0] <= max(x1, x2)
                and min(y1, y2) <= point[1] <= max(y1, y2)
            ):
                rect_action = "move"
                rect_last = point
                return

        rect_start = point
        rect_end = point
        rect_action = "draw"

    elif roi_type == "Circle":
        if circle_center and circle_radius > 0:
            if distance(point, circle_center) < HANDLE_RADIUS / zoom:
                circle_action = "move"
                circle_last = point
                return

            edge_distance = abs(
                distance(point, circle_center) - circle_radius
            )

            if edge_distance < HANDLE_RADIUS / zoom:
                circle_action = "resize"
                return

        circle_center = point
        circle_radius = 0
        circle_action = "draw"

    elif roi_type == "Polygon":
        # Click first point to close polygon.
        if (
            len(polygon_points) >= 3
            and not polygon_finished
            and distance(point, polygon_points[0]) < HANDLE_RADIUS / zoom
        ):
            polygon_finished = True
            redraw_roi_overlay()
            return

        # Drag existing point.
        for i, p in enumerate(polygon_points):
            if distance(point, p) < HANDLE_RADIUS / zoom:
                polygon_drag_index = i
                return

        if not polygon_finished:
            polygon_points.append(point)
            redraw_roi_overlay()


def roi_drag(event):
    global rect_end, rect_start, rect_action, rect_last
    global circle_radius, circle_center, circle_action, circle_last
    global polygon_drag_index
    global pan_x, pan_y, pan_start

    if master_image is None:
        return

    # Middle mouse = pan
    if pan_start is not None:
        pan_x += event.x - pan_start[0]
        pan_y += event.y - pan_start[1]
        pan_start = (event.x, event.y)
        redraw_canvas()
        return

    point = canvas_to_image(event.x, event.y)
    if point is None:
        return

    if roi_type == "Rectangle" and rect_action:
        if rect_action == "draw":
            rect_end = point

        elif rect_action == "resize_start":
            rect_start = point

        elif rect_action == "resize_end":
            rect_end = point

        elif rect_action == "move" and rect_last:
            dx = point[0] - rect_last[0]
            dy = point[1] - rect_last[1]

            rect_start = (
                rect_start[0] + dx,
                rect_start[1] + dy
            )
            rect_end = (
                rect_end[0] + dx,
                rect_end[1] + dy
            )

            rect_last = point

    elif roi_type == "Circle" and circle_action:
        if circle_action == "draw":
            circle_center = circle_center or point
            circle_radius = int(
                distance(point, circle_center)
            )

        elif circle_action == "resize":
            circle_radius = int(
                distance(point, circle_center)
            )

        elif circle_action == "move" and circle_last:
            dx = point[0] - circle_last[0]
            dy = point[1] - circle_last[1]

            circle_center = (
                circle_center[0] + dx,
                circle_center[1] + dy
            )
            circle_last = point

    elif roi_type == "Polygon" and polygon_drag_index is not None:
        polygon_points[polygon_drag_index] = point

    redraw_roi_overlay()


def roi_release(event):
    global rect_action, rect_last
    global circle_action, circle_last
    global polygon_drag_index, pan_start

    rect_action = None
    rect_last = None
    circle_action = None
    circle_last = None
    polygon_drag_index = None

    if event.num == 2:
        pan_start = None


def zoom_canvas(event):
    """
    Zoom around the mouse cursor.

    The point under the cursor stays under the cursor after zooming,
    instead of the image drifting toward the left/top.
    """
    global zoom, pan_x, pan_y

    if master_image is None:
        return

    # Mouse-wheel direction.
    if getattr(event, "delta", 0) > 0 or getattr(event, "num", 0) == 4:
        new_zoom = min(MAX_ZOOM, zoom * ZOOM_FACTOR)
    else:
        new_zoom = max(MIN_ZOOM, zoom / ZOOM_FACTOR)

    if new_zoom == zoom:
        return

    # Convert the cursor position to image coordinates BEFORE changing zoom.
    image_point = canvas_to_image(event.x, event.y)

    old_zoom = zoom
    zoom = new_zoom

    # Keep that exact image point underneath the cursor.
    if image_point is not None:
        pan_x = event.x - image_point[0] * zoom
        pan_y = event.y - image_point[1] * zoom

    redraw_canvas()




def clear_roi():
    clear_roi_data()
    redraw_canvas()
    status_label.config(text="ROI cleared. Select a new ROI.")



def create_training_roi_mask():
    """Create a full-resolution mask from the currently selected ROI."""
    if master_image is None:
        return None

    h, w = master_image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    if roi_type == "Rectangle":
        if rect_start is None or rect_end is None:
            return None

        x1, y1 = map(int, rect_start)
        x2, y2 = map(int, rect_end)

        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))

        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w - 1, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h - 1, y2))

        cv2.rectangle(
            mask,
            (x1, y1),
            (x2, y2),
            255,
            -1
        )

    elif roi_type == "Circle":
        if circle_center is None or circle_radius <= 0:
            return None

        cx, cy = map(int, circle_center)
        radius = int(circle_radius)

        cv2.circle(
            mask,
            (cx, cy),
            radius,
            255,
            -1
        )

    elif roi_type == "Polygon":
        if not polygon_finished or len(polygon_points) < 3:
            return None

        points = np.array(
            [[int(x), int(y)] for x, y in polygon_points],
            dtype=np.int32
        )

        cv2.fillPoly(mask, [points], 255)

    return mask


def train_pattern():
    """Train the shared ORB master model from the current master ROI."""
    if master_image is None:
        messagebox.showwarning(
            "Train Pattern",
            "Load a master image first."
        )
        return

    if not roi_confirmed:
        messagebox.showwarning(
            "Train Pattern",
            "Confirm / Save the ROI before training."
        )
        return

    mask = create_training_roi_mask()

    if mask is None:
        messagebox.showerror(
            "Train Pattern",
            "Could not create a valid ROI mask."
        )
        return

    x, y, w, h = cv2.boundingRect(mask)

    if w <= 5 or h <= 5:
        messagebox.showwarning(
            "Train Pattern",
            "The ROI is too small. Select a larger ROI."
        )
        return

    roi_color = master_image[y:y + h, x:x + w].copy()
    roi_mask = mask[y:y + h, x:x + w]

    roi_gray = cv2.cvtColor(
        roi_color,
        cv2.COLOR_BGR2GRAY
    )

    roi_gray = cv2.bitwise_and(
        roi_gray,
        roi_gray,
        mask=roi_mask
    )

    # Same ORB training settings used by the existing project.
    orb = cv2.ORB_create(
        nfeatures=4000,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=15,
        patchSize=31,
        fastThreshold=10
    )

    keypoints, descriptors = orb.detectAndCompute(
        roi_gray,
        roi_mask
    )

    if descriptors is None or len(keypoints) < 10:
        messagebox.showwarning(
            "Training Failed",
            f"Only {len(keypoints)} features were found.\n\n"
            "Select a clearer or larger ROI containing enough detail."
        )
        status_label.config(
            text=f"Training failed: {len(keypoints)} features found.",
            fg="#d62828"
        )
        return

    # Clear old model files so retraining replaces the previous model.
    for filename in (
        "master_pattern.png",
        "descriptors.npy",
        "keypoints.npy",
        "training_info.json"
    ):
        old_file = MODEL_DIR / filename
        if old_file.exists():
            old_file.unlink()

    cv2.imwrite(
        str(MODEL_DIR / "master_pattern.png"),
        roi_gray
    )

    np.save(
        str(MODEL_DIR / "descriptors.npy"),
        descriptors
    )

    keypoint_data = []

    for kp in keypoints:
        keypoint_data.append([
            kp.pt[0],
            kp.pt[1],
            kp.size,
            kp.angle,
            kp.response,
            kp.octave,
            kp.class_id
        ])

    np.save(
        str(MODEL_DIR / "keypoints.npy"),
        np.array(
            keypoint_data,
            dtype=np.float32
        )
    )

    training_info = {
        "source_image": str(master_image_path),
        "roi_type": roi_type,
        "roi_x": int(x),
        "roi_y": int(y),
        "roi_width": int(w),
        "roi_height": int(h),
        "keypoint_count": int(len(keypoints))
    }

    (MODEL_DIR / "training_info.json").write_text(
        json.dumps(training_info, indent=4),
        encoding="utf-8"
    )

    # Save the ROI/configuration as well.
    save_roi()

    status_label.config(
        text=f"Pattern trained successfully: {len(keypoints)} features.",
        fg="#159447"
    )

    messagebox.showinfo(
        "Training Complete",
        "Pattern training completed successfully.\n\n"
        f"Features detected: {len(keypoints)}\n"
        f"Model saved to:\n{MODEL_DIR}"
    )


def retrain_pattern():
    """Retrain by replacing the existing shared model."""
    global roi_confirmed

    # Training uses the latest ROI and overwrites the old model.
    if not roi_confirmed:
        messagebox.showwarning(
            "Retrain Pattern",
            "Confirm / Save the updated ROI before retraining."
        )
        return

    train_pattern()


def save_roi():
    if master_image is None:
        messagebox.showwarning(
            "ROI",
            "Load a master image first."
        )
        return

    valid = (
        (roi_type == "Rectangle" and rect_start and rect_end)
        or
        (roi_type == "Circle" and circle_center and circle_radius > 0)
        or
        (roi_type == "Polygon" and polygon_finished and len(polygon_points) >= 3)
    )

    if not valid:
        messagebox.showwarning(
            "ROI",
            "Create a valid ROI before saving."
        )
        return

    global roi_confirmed
    roi_confirmed = True

    data = {
        "roi_type": roi_type,
        "master_image": str(master_image_path) if master_image_path else None,
        "rectangle": {
            "start": rect_start,
            "end": rect_end
        },
        "circle": {
            "center": circle_center,
            "radius": circle_radius
        },
        "polygon": {
            "points": polygon_points,
            "finished": polygon_finished
        }
    }

    def json_ready(value):
        if isinstance(value, tuple):
            return [json_ready(v) for v in value]
        if isinstance(value, list):
            return [json_ready(v) for v in value]
        if isinstance(value, dict):
            return {k: json_ready(v) for k, v in value.items()}
        return value

    roi_file = CONFIG_DIR / "roi.json"
    roi_file.write_text(
        json.dumps(json_ready(data), indent=4),
        encoding="utf-8"
    )

    status_label.config(
        text=f"{roi_type} ROI saved successfully."
    )


def load_master_image():
    global master_image, master_image_path

    file_path = filedialog.askopenfilename(
        title="Select Master Image",
        filetypes=[
            (
                "Image Files",
                "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"
            ),
            ("All Files", "*.*")
        ]
    )

    if not file_path:
        return

    image = cv2.imread(file_path)

    if image is None:
        messagebox.showerror(
            "Master Image",
            "Could not read the selected image."
        )
        return

    try:
        source = Path(file_path)
        destination = MASTER_DIR / source.name
        destination.write_bytes(source.read_bytes())

        master_image = image
        master_image_path = str(destination)

        clear_roi_data()
        fit_image_to_canvas()
        redraw_canvas()

        status_label.config(
            text=f"Master image loaded: {source.name}"
        )

    except Exception as e:
        messagebox.showerror(
            "Error",
            f"Could not save master image.\\n\\n{e}"
        )


# ============================================================
# DEVELOPER UI
# ============================================================

root = tk.Tk()
root.title("Pattern Matching System - Developer")
root.geometry("1200x750")
root.minsize(900, 600)
root.configure(bg="#eef2f6")


# ============================================================
# HEADER
# ============================================================

header = tk.Frame(root, bg="#16212b", height=75)
header.pack(fill="x")
header.pack_propagate(False)

try:
    logo_label = load_company_logo(header)
    logo_label.pack(
        side="left",
        padx=(18, 12),
        pady=9
    )
except Exception as exc:
    tk.Label(
        header,
        text="LOGO",
        bg="#16212b",
        fg="#aebbc7",
        font=("Arial", 9)
    ).pack(
        side="left",
        padx=(20, 18)
    )

tk.Label(
    header,
    text="PATTERN MATCHING SYSTEM",
    bg="#16212b",
    fg="white",
    font=("Arial", 20, "bold")
).pack(
    side="left",
    padx=10
)

tk.Button(
    header,
    text="←",
    command=back_to_login,
    bg="#16212b",
    fg="white",
    activebackground="#253746",
    activeforeground="white",
    relief="flat",
    bd=0,
    font=("Arial", 20, "bold"),
    cursor="hand2"
).pack(
    side="right",
    padx=(0, 10)
)

tk.Button(
    header,
    text="CUSTOMER PAGE",
    command=open_customer_page,
    bg="#1467b3",
    fg="white",
    activebackground="#0f5594",
    activeforeground="white",
    relief="flat",
    bd=0,
    font=("Arial", 9, "bold"),
    cursor="hand2",
    padx=10,
    pady=5
).pack(
    side="right",
    padx=(5, 10)
)

tk.Label(
    header,
    text="DEVELOPER",
    bg="#16212b",
    fg="#65c18c",
    font=("Arial", 11, "bold")
).pack(
    side="right",
    padx=25
)


# ============================================================
# MAIN AREA
# ============================================================

main = tk.Frame(root, bg="#eef2f6")
main.pack(fill="both", expand=True, padx=20, pady=20)

# ------------------------------------------------------------
# LEFT - MASTER IMAGE
# ------------------------------------------------------------

left_panel = tk.Frame(
    main,
    bg="white",
    highlightthickness=1,
    highlightbackground="#d6dde5"
)
left_panel.pack(side="left", fill="both", expand=True, padx=(0, 10))

tk.Label(
    left_panel,
    text="MASTER IMAGE",
    bg="white",
    fg="#17212b",
    font=("Arial", 13, "bold")
).pack(anchor="w", padx=15, pady=(15, 10))

image_area = tk.Frame(
    left_panel,
    bg="#e8edf2"
)
image_area.pack(fill="both", expand=True, padx=15, pady=(0, 15))

image_canvas = tk.Canvas(
    image_area,
    bg="#e8edf2",
    highlightthickness=0
)
image_canvas.pack(fill="both", expand=True)
image_canvas.update_idletasks()

image_canvas.bind("<Button-1>", roi_press)
image_canvas.bind("<B1-Motion>", roi_drag)
image_canvas.bind("<ButtonRelease-1>", roi_release)

image_canvas.bind("<Button-2>", roi_press)
image_canvas.bind("<B2-Motion>", roi_drag)
image_canvas.bind("<ButtonRelease-2>", roi_release)

def image_wheel_zoom(event):
    zoom_canvas(event)
    return "break"


image_canvas.bind("<MouseWheel>", image_wheel_zoom)
image_canvas.bind("<Button-4>", image_wheel_zoom)
image_canvas.bind("<Button-5>", image_wheel_zoom)


# ------------------------------------------------------------
# RIGHT - DEVELOPER CONTROLS
# ------------------------------------------------------------

# ============================================================
# SCROLLABLE DEVELOPER SETTINGS PANEL
# ============================================================

right_outer = tk.Frame(
    main,
    bg="#eef2f6",
    width=380
)

right_outer.pack(
    side="right",
    fill="y"
)

right_outer.pack_propagate(False)

right_canvas = tk.Canvas(
    right_outer,
    bg="white",
    highlightthickness=0
)

right_scrollbar = tk.Scrollbar(
    right_outer,
    orient="vertical",
    command=right_canvas.yview
)

right_canvas.configure(
    yscrollcommand=right_scrollbar.set
)

right_scrollbar.pack(
    side="right",
    fill="y"
)

right_canvas.pack(
    side="left",
    fill="both",
    expand=True
)

right_panel = tk.Frame(
    right_canvas,
    bg="white"
)

right_window = right_canvas.create_window(
    (0, 0),
    window=right_panel,
    anchor="nw"
)


def update_right_scroll(event=None):
    right_canvas.configure(
        scrollregion=right_canvas.bbox("all")
    )


def resize_right_panel(event):
    right_canvas.itemconfigure(
        right_window,
        width=event.width
    )


right_panel.bind(
    "<Configure>",
    update_right_scroll
)

right_canvas.bind(
    "<Configure>",
    resize_right_panel
)


def scroll_right_panel(event):
    right_canvas.yview_scroll(
        int(-1 * (event.delta / 120)),
        "units"
    )


right_canvas.bind(
    "<MouseWheel>",
    scroll_right_panel
)

# Allow the mouse wheel to scroll the Developer settings even when the
# pointer is over a child control inside the scrollable panel.
right_panel.bind_all(
    "<MouseWheel>",
    scroll_right_panel
)


tk.Label(
    right_panel,
    text="DEVELOPER CONTROLS",
    bg="white",
    fg="#17212b",
    font=("Arial", 13, "bold")
).pack(anchor="w", padx=20, pady=(20, 15))


def button(text, command):
    return tk.Button(
        right_panel,
        text=text,
        command=command,
        bg="#1467b3",
        fg="white",
        activebackground="#0f5594",
        activeforeground="white",
        relief="flat",
        font=("Arial", 10, "bold"),
        cursor="hand2",
        pady=10
    )


def select_roi():
    select_roi_type(roi_type_var.get())




def save_configuration():
    try:
        update_matching_settings()
        save_roi()

        config_file = CONFIG_DIR / "pattern_config.json"

        configuration = {
            "matching_threshold": float(matching_threshold),
            "matching_score": float(matching_score),
            "angle_min": float(angle_min),
            "angle_max": float(angle_max)
        }

        config_file.write_text(
            json.dumps(configuration, indent=4),
            encoding="utf-8"
        )

        # Keep the old text file too, so existing project files are not
        # unexpectedly removed.
        legacy_file = CONFIG_DIR / "pattern_config.txt"
        legacy_file.write_text(
            "Pattern Matching Configuration\n"
            f"Matching Threshold: {matching_threshold:.2f}\n"
            f"Matching Score: {matching_score:.2f}\n"
            f"Angle Range: {angle_min:.0f}° to {angle_max:.0f}°\n"
            "Status: Developer configuration saved\n",
            encoding="utf-8"
        )

        status_label.config(
            text="Configuration saved successfully.",
            fg="#159447"
        )

        messagebox.showinfo(
            "Saved",
            "Pattern configuration and matching settings were saved."
        )

    except Exception as e:
        messagebox.showerror(
            "Error",
            f"Could not save configuration.\n\n{e}"
        )




tk.Label(
    right_panel,
    text="ROI SHAPE",
    bg="white",
    fg="#65717d",
    font=("Arial", 9, "bold")
).pack(anchor="w", padx=20, pady=(0, 4))

roi_type_var = tk.StringVar(value="Rectangle")

roi_menu = tk.OptionMenu(
    right_panel,
    roi_type_var,
    "Rectangle",
    "Circle",
    "Polygon",
    command=select_roi_type
)
roi_menu.config(
    bg="white",
    fg="#17212b",
    relief="solid",
    bd=1,
    font=("Arial", 10)
)
roi_menu.pack(fill="x", padx=20, pady=(0, 8))


# ============================================================
# MATCHING SETTINGS
# ============================================================

tk.Label(
    right_panel,
    text="MATCHING SETTINGS",
    bg="white",
    fg="#17212b",
    font=("Arial", 11, "bold")
).pack(
    anchor="w",
    padx=20,
    pady=(18, 8)
)


def add_adjustable_setting(
    parent,
    label_text,
    initial_value,
    minimum,
    maximum,
    resolution,
    formatter
):
    """
    Creates a synchronized Scale + Entry control.

    The user can:
      - drag the slider
      - type directly into the value box
      - press Enter or leave the box to apply the value

    Returns the Tk variables and update function.
    """
    row = tk.Frame(parent, bg="white")
    row.pack(fill="x", padx=20, pady=5)

    tk.Label(
        row,
        text=label_text,
        bg="white",
        fg="#65717d",
        font=("Arial", 9, "bold")
    ).pack(anchor="w")

    controls = tk.Frame(row, bg="white")
    controls.pack(fill="x", pady=(3, 0))

    variable = tk.DoubleVar(value=initial_value)
    entry_var = tk.StringVar(value=formatter(initial_value))

    scale = tk.Scale(
        controls,
        from_=minimum,
        to=maximum,
        resolution=resolution,
        orient="horizontal",
        variable=variable,
        showvalue=False,
        highlightthickness=0,
        bg="white",
        troughcolor="#d6dde5",
        activebackground="#1467b3",
        length=180
    )
    scale.pack(
        side="left",
        fill="x",
        expand=True
    )

    entry = tk.Entry(
        controls,
        textvariable=entry_var,
        width=8,
        justify="center",
        font=("Arial", 10),
        relief="solid",
        bd=1
    )
    entry.pack(
        side="right",
        padx=(8, 0),
        ipady=3
    )

    def clamp(value):
        return max(minimum, min(maximum, value))

    def set_value(value):
        value = clamp(round(float(value) / resolution) * resolution)
        variable.set(value)
        entry_var.set(formatter(value))
        return value

    def slider_changed(value):
        value = set_value(float(value))
        return value

    scale.config(command=slider_changed)

    def entry_changed(event=None):
        try:
            value = float(entry_var.get().strip())
            value = set_value(value)
        except (ValueError, TypeError):
            entry_var.set(formatter(variable.get()))

    entry.bind("<Return>", entry_changed)
    entry.bind("<FocusOut>", entry_changed)

    return variable, entry_var, entry_changed


threshold_var, threshold_text, _ = add_adjustable_setting(
    right_panel,
    "Threshold",
    matching_threshold,
    0.00,
    1.00,
    0.01,
    lambda v: f"{v:.2f}"
)


score_var, score_text, _ = add_adjustable_setting(
    right_panel,
    "Score",
    matching_score,
    0.00,
    1.00,
    0.01,
    lambda v: f"{v:.2f}"
)


angle_min = -180.0
angle_max = 180.0

angle_min_var, angle_min_text, _ = add_adjustable_setting(
    right_panel,
    "Minimum Angle",
    angle_min,
    -180.0,
    180.0,
    1.0,
    lambda v: f"{v:.0f}°"
)

angle_max_var, angle_max_text, _ = add_adjustable_setting(
    right_panel,
    "Maximum Angle",
    angle_max,
    -180.0,
    180.0,
    1.0,
    lambda v: f"{v:.0f}°"
)


def update_matching_settings():
    global matching_threshold, matching_score
    global angle_min, angle_max

    try:
        matching_threshold = max(0.00, min(1.00, float(threshold_text.get())))
    except (ValueError, TypeError):
        matching_threshold = threshold_var.get()

    try:
        matching_score = max(0.00, min(1.00, float(score_text.get())))
    except (ValueError, TypeError):
        matching_score = score_var.get()

    try:
        angle_min = max(-180.0, min(180.0, float(
            angle_min_text.get().replace("°", "").strip()
        )))
    except (ValueError, TypeError):
        angle_min = angle_min_var.get()

    try:
        angle_max = max(-180.0, min(180.0, float(
            angle_max_text.get().replace("°", "").strip()
        )))
    except (ValueError, TypeError):
        angle_max = angle_max_var.get()

    # Keep the range logically valid.
    if angle_min > angle_max:
        angle_min, angle_max = angle_max, angle_min

    threshold_var.set(matching_threshold)
    score_var.set(matching_score)
    angle_min_var.set(angle_min)
    angle_max_var.set(angle_max)

    threshold_text.set(f"{matching_threshold:.2f}")
    score_text.set(f"{matching_score:.2f}")
    angle_min_text.set(f"{angle_min:.0f}°")
    angle_max_text.set(f"{angle_max:.0f}°")


# Update the actual globals whenever the sliders move.
def threshold_setting_changed(value):
    global matching_threshold
    matching_threshold = float(value)
    threshold_text.set(f"{matching_threshold:.2f}")


def score_setting_changed(value):
    global matching_score
    matching_score = float(value)
    score_text.set(f"{matching_score:.2f}")


def angle_min_setting_changed(value):
    global angle_min
    angle_min = float(value)
    angle_min_text.set(f"{angle_min:.0f}°")


def angle_max_setting_changed(value):
    global angle_max
    angle_max = float(value)
    angle_max_text.set(f"{angle_max:.0f}°")


# Rebind scale callbacks after the helper's generic callbacks so the
# Developer variables are always updated immediately.
threshold_var.trace_add(
    "write",
    lambda *_: threshold_setting_changed(threshold_var.get())
)

score_var.trace_add(
    "write",
    lambda *_: score_setting_changed(score_var.get())
)

angle_min_var.trace_add(
    "write",
    lambda *_: angle_min_setting_changed(angle_min_var.get())
)

angle_max_var.trace_add(
    "write",
    lambda *_: angle_max_setting_changed(angle_max_var.get())
)

button(
    "Load Master Image",
    load_master_image
).pack(fill="x", padx=20, pady=5)

button(
    "Confirm / Save ROI",
    save_roi
).pack(fill="x", padx=20, pady=5)

button(
    "Clear / Reselect ROI",
    clear_roi
).pack(fill="x", padx=20, pady=5)

button(
    "Fit / Reset View",
    fit_image_to_canvas
).pack(fill="x", padx=20, pady=5)

button(
    "Train Pattern",
    train_pattern
).pack(fill="x", padx=20, pady=5)

button(
    "Retrain Pattern",
    retrain_pattern
).pack(fill="x", padx=20, pady=5)

button(
    "Save Configuration",
    save_configuration
).pack(fill="x", padx=20, pady=5)


# ============================================================
# STATUS
# ============================================================

status_frame = tk.Frame(
    root,
    bg="#ffffff",
    height=45
)
status_frame.pack(fill="x", side="bottom")

status_label = tk.Label(
    status_frame,
    text="Ready.",
    bg="#ffffff",
    fg="#65717d",
    font=("Arial", 9)
)
status_label.pack(side="left", padx=20, pady=10)

root.mainloop()