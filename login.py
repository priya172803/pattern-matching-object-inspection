import tkinter as tk
from tkinter import messagebox
import subprocess
import sys
from pathlib import Path
from PIL import Image, ImageTk

# ============================================================
# PATTERN MATCHING SYSTEM - LOGIN
# ============================================================

DEVELOPER_USER_ID = "developer"
DEVELOPER_PASSWORD = "developer123"

CUSTOMER_USER_ID = "customer"
CUSTOMER_PASSWORD = "customer123"

BASE_DIR = Path(__file__).resolve().parent

# These are the ONLY application files the login launches.
DEVELOPER_FILE = BASE_DIR / "developer_ui.py"
CUSTOMER_FILE = BASE_DIR / "customer_ui.py"



LOGO_PATH = BASE_DIR / "Saatvik_Solutions_Logo.png"


def load_company_logo(parent, width=170, height=56):
    """
    Load Saatvik Solutions logo from the same folder as login.py.
    Keeps a strong reference to the Tk image so it remains visible.
    """
    if not LOGO_PATH.exists():
        raise FileNotFoundError(
            f"Company logo not found:\n{LOGO_PATH}"
        )

    image = Image.open(LOGO_PATH).convert("RGBA")
    image.thumbnail((width, height), Image.Resampling.LANCZOS)

    photo = ImageTk.PhotoImage(image)

    label = tk.Label(
        parent,
        image=photo,
        bg="#16212b",
        bd=0,
        highlightthickness=0
    )
    label.image = photo
    return label


def launch_application(role):
    """Launch the UI belonging to the authenticated role."""
    if role == "developer":
        app_file = DEVELOPER_FILE
    else:
        app_file = CUSTOMER_FILE

    if not app_file.exists():
        messagebox.showerror(
            "Application Not Found",
            f"Could not find:\n\n{app_file}\n\n"
            f"Make sure {app_file.name} is in the same folder as login.py."
        )
        return

    try:
        subprocess.Popen(
            [sys.executable, str(app_file)],
            cwd=str(BASE_DIR)
        )

        # Authentication succeeded and the correct UI has been launched.
        login.destroy()

    except Exception as exc:
        messagebox.showerror(
            "Could Not Open Application",
            f"Could not start {app_file.name}.\n\n{exc}"
        )


def select_role(role):
    role_var.set(role)

    if role == "developer":
        developer_button.configure(
            bg="#1467b3",
            fg="white"
        )
        customer_button.configure(
            bg="white",
            fg="#17212b"
        )
        title_label.configure(
            text="DEVELOPER LOGIN"
        )
    else:
        customer_button.configure(
            bg="#1467b3",
            fg="white"
        )
        developer_button.configure(
            bg="white",
            fg="#17212b"
        )
        title_label.configure(
            text="CUSTOMER LOGIN"
        )

    error_label.configure(text="")
    user_entry.focus_set()


def authenticate():
    role = role_var.get()
    user_id = user_entry.get().strip()
    password = password_entry.get()

    if not role:
        error_label.configure(
            text="Please select Developer or Customer."
        )
        return

    if role == "developer":
        valid = (
            user_id == DEVELOPER_USER_ID
            and password == DEVELOPER_PASSWORD
        )
    else:
        valid = (
            user_id == CUSTOMER_USER_ID
            and password == CUSTOMER_PASSWORD
        )

    if not valid:
        error_label.configure(
            text="Invalid User ID or Password."
        )
        password_entry.delete(0, "end")
        password_entry.focus_set()
        return

    launch_application(role)


# ============================================================
# LOGIN WINDOW
# ============================================================

login = tk.Tk()
login.title("Pattern Matching System | Login")
login.geometry("800x600")
login.minsize(650, 500)
login.resizable(True, True)
login.configure(bg="#eef2f6")

main = tk.Frame(
    login,
    bg="#eef2f6"
)
main.pack(
    fill="both",
    expand=True
)

# Header
header = tk.Frame(
    main,
    bg="#16212b",
    height=125
)
header.pack(fill="x")
header.pack_propagate(False)

try:
    logo_label = load_company_logo(header)
    logo_label.pack(
        side="left",
        padx=(30, 20),
        pady=34
    )
except Exception as exc:
    # Keep the login page usable if the logo file is missing/corrupt.
    messagebox.showwarning(
        "Company Logo",
        f"Could not load company logo:\n\n{exc}"
    )

header_text = tk.Frame(
    header,
    bg="#16212b"
)
header_text.pack(
    side="left",
    fill="y",
    pady=28
)

tk.Label(
    header_text,
    text="PATTERN MATCHING SYSTEM",
    bg="#16212b",
    fg="white",
    font=("Arial", 24, "bold")
).pack(anchor="w")

tk.Label(
    header_text,
    text="Machine Vision Inspection",
    bg="#16212b",
    fg="#aebbc7",
    font=("Arial", 11)
).pack(
    anchor="w",
    pady=(4, 0)
)

# Center area
center = tk.Frame(
    main,
    bg="#eef2f6"
)
center.pack(
    fill="both",
    expand=True,
    padx=80,
    pady=35
)

role_var = tk.StringVar(value="")

tk.Label(
    center,
    text="SELECT LOGIN TYPE",
    bg="#eef2f6",
    fg="#17212b",
    font=("Arial", 11, "bold")
).pack(
    anchor="w",
    pady=(0, 10)
)

role_frame = tk.Frame(
    center,
    bg="#eef2f6"
)
role_frame.pack(fill="x")

developer_button = tk.Button(
    role_frame,
    text="DEVELOPER LOGIN",
    command=lambda: select_role("developer"),
    bg="white",
    fg="#17212b",
    relief="flat",
    font=("Arial", 11, "bold"),
    cursor="hand2",
    pady=14
)
developer_button.pack(
    side="left",
    expand=True,
    fill="x",
    padx=(0, 7)
)

customer_button = tk.Button(
    role_frame,
    text="CUSTOMER LOGIN",
    command=lambda: select_role("customer"),
    bg="white",
    fg="#17212b",
    relief="flat",
    font=("Arial", 11, "bold"),
    cursor="hand2",
    pady=14
)
customer_button.pack(
    side="left",
    expand=True,
    fill="x",
    padx=(7, 0)
)

form = tk.Frame(
    center,
    bg="white",
    padx=35,
    pady=25,
    highlightthickness=1,
    highlightbackground="#d6dde5"
)
form.pack(
    fill="x",
    pady=18
)

title_label = tk.Label(
    form,
    text="SELECT LOGIN TYPE",
    bg="white",
    fg="#17212b",
    font=("Arial", 14, "bold")
)
title_label.pack(
    anchor="w",
    pady=(0, 16)
)

tk.Label(
    form,
    text="User ID",
    bg="white",
    fg="#65717d",
    font=("Arial", 10, "bold")
).pack(anchor="w")

user_entry = tk.Entry(
    form,
    font=("Arial", 12),
    relief="solid",
    bd=1
)
user_entry.pack(
    fill="x",
    pady=(4, 12),
    ipady=6
)

tk.Label(
    form,
    text="Password",
    bg="white",
    fg="#65717d",
    font=("Arial", 10, "bold")
).pack(anchor="w")

password_entry = tk.Entry(
    form,
    show="*",
    font=("Arial", 12),
    relief="solid",
    bd=1
)
password_entry.pack(
    fill="x",
    pady=(4, 7),
    ipady=6
)

error_label = tk.Label(
    form,
    text="",
    bg="white",
    fg="#d62828",
    font=("Arial", 9)
)
error_label.pack(
    anchor="w",
    pady=(2, 7)
)

tk.Button(
    form,
    text="LOGIN",
    command=authenticate,
    bg="#159447",
    fg="white",
    activebackground="#117b3a",
    activeforeground="white",
    relief="flat",
    font=("Arial", 11, "bold"),
    cursor="hand2",
    pady=12
).pack(fill="x")

tk.Label(
    center,
    text="Select your account type and enter your credentials.",
    bg="#eef2f6",
    fg="#65717d",
    font=("Arial", 9)
).pack()

login.bind(
    "<Return>",
    lambda event: authenticate()
)

login.protocol(
    "WM_DELETE_WINDOW",
    login.destroy
)

user_entry.focus_set()

login.mainloop()