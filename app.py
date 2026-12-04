import csv
import io
import math
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(page_title="NE 111 Plot Digitizer", layout="wide")

PALETTE = [
    "#E6194B",  # Red
    "#3CB44B",  # Green
    "#4363D8",  # Blue
    "#F58231",  # Orange
    "#911EB4",  # Purple
    "#008080",  # Teal
    "#F032E6",  # Magenta
    "#9A6324",  # Brown
    "#800000",  # Maroon
    "#469990",  # Cyan-Teal
]


def init_state() -> None:
    defaults = {
        "file_signature": None,
        "cal_points": [],  # [(u0, v0), (ux, vx), (uy, vy)] in original image pixels
        "phase": "Phase 1: Axis Calibration",
        "x_label": "x-label",
        "y_label": "y-label",
        "x_scale": "Linear",
        "y_scale": "Linear",
        "x0": 0.0,
        "x1": 10.0,
        "y0": 0.0,
        "y1": 10.0,
        "datasets": {
            "Dataset 1": {
                "color": PALETTE[0],
                "points": [],  # list of {"u": float, "v": float, "x": float, "y": float}
            }
        },
        "active_dataset": "Dataset 1",
        "color_idx": 1,
        "last_click_token": None,
        "editor_rev": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def load_image(uploaded_file) -> Image.Image:
    """Load PNG, JPG, GIF, or TIFF (color or greyscale) and normalize to RGB for overlay drawing."""
    img = Image.open(uploaded_file)
    if getattr(img, "is_animated", False):
        img.seek(0)
    return img.convert("RGB")


def validate_calibration(
    cal_points: list[tuple[float, float]],
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    x_scale: str,
    y_scale: str,
) -> tuple[bool, str]:
    if len(cal_points) < 3:
        return False, "Click 3 calibration points: Origin, X-Axis Reference, and Y-Axis Reference."
    if math.isclose(x0, x1):
        return False, "X-axis origin and reference values cannot be equal."
    if math.isclose(y0, y1):
        return False, "Y-axis origin and reference values cannot be equal."
    if x_scale == "Logarithmic" and (x0 <= 0 or x1 <= 0):
        return False, "Logarithmic X-axis requires strictly positive values (> 0)."
    if y_scale == "Logarithmic" and (y0 <= 0 or y1 <= 0):
        return False, "Logarithmic Y-axis requires strictly positive values (> 0)."

    (u0, v0), (ux, vx), (uy, vy) = cal_points
    basis = np.array([[ux - u0, uy - u0], [vx - v0, vy - v0]], dtype=float)
    if abs(np.linalg.det(basis)) < 1e-6:
        return False, "Calibration points are collinear. Reset and select non-collinear axis points."
    return True, "Calibration valid."


def pixel_to_data(
    u: float,
    v: float,
    cal_points: list[tuple[float, float]],
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    x_scale: str,
    y_scale: str,
) -> tuple[float, float]:
    """Convert original image pixel (u, v) to data coordinates (x, y), compensating for rotation/skew."""
    (u0, v0), (ux, vx), (uy, vy) = cal_points
    basis = np.array([[ux - u0, uy - u0], [vx - v0, vy - v0]], dtype=float)
    disp = np.array([u - u0, v - v0], dtype=float)
    alpha, beta = np.linalg.solve(basis, disp)

    if x_scale == "Linear":
        x = x0 + alpha * (x1 - x0)
    else:
        log_x0, log_x1 = math.log10(x0), math.log10(x1)
        x = 10 ** (log_x0 + alpha * (log_x1 - log_x0))

    if y_scale == "Linear":
        y = y0 + beta * (y1 - y0)
    else:
        log_y0, log_y1 = math.log10(y0), math.log10(y1)
        y = 10 ** (log_y0 + beta * (log_y1 - log_y0))

    return float(x), float(y)


def data_to_pixel(
    x: float,
    y: float,
    cal_points: list[tuple[float, float]],
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    x_scale: str,
    y_scale: str,
) -> tuple[float, float] | None:
    """Inverse transform: convert edited data coordinates (x, y) back to image pixels (u, v)."""
    if x_scale == "Logarithmic" and x <= 0:
        return None
    if y_scale == "Logarithmic" and y <= 0:
        return None

    if x_scale == "Linear":
        alpha = (x - x0) / (x1 - x0)
    else:
        alpha = (math.log10(x) - math.log10(x0)) / (math.log10(x1) - math.log10(x0))

    if y_scale == "Linear":
        beta = (y - y0) / (y1 - y0)
    else:
        beta = (math.log10(y) - math.log10(y0)) / (math.log10(y1) - math.log10(y0))

    (u0, v0), (ux, vx), (uy, vy) = cal_points
    u = u0 + alpha * (ux - u0) + beta * (uy - u0)
    v = v0 + alpha * (vx - v0) + beta * (vy - v0)
    return float(u), float(v)


def recompute_all_points() -> None:
    """Update data values of all existing points if calibration bounds or scale types change."""
    valid, _ = validate_calibration(
        st.session_state.cal_points,
        st.session_state.x0,
        st.session_state.x1,
        st.session_state.y0,
        st.session_state.y1,
        st.session_state.x_scale,
        st.session_state.y_scale,
    )
    if not valid:
        return
    for ds in st.session_state.datasets.values():
        for pt in ds["points"]:
            x, y = pixel_to_data(
                pt["u"],
                pt["v"],
                st.session_state.cal_points,
                st.session_state.x0,
                st.session_state.x1,
                st.session_state.y0,
                st.session_state.y1,
                st.session_state.x_scale,
                st.session_state.y_scale,
            )
            pt["x"], pt["y"] = x, y


def render_annotated_image(
    base_img: Image.Image,
    zoom: float,
    cal_points: list[tuple[float, float]],
    datasets: dict,
    active_dataset: str,
) -> Image.Image:
    """Scale image by zoom factor and draw calibration axes + color-coded dataset markers."""
    w, h = base_img.size
    zoomed_w = max(1, int(round(w * zoom)))
    zoomed_h = max(1, int(round(h * zoom)))
    canvas = base_img.resize((zoomed_w, zoomed_h), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(canvas)

    # Draw calibration axes and high-contrast markers
    cal_labels = ["Origin", "X-Ref", "Y-Ref"]
    cal_colors = ["#00BCD4", "#FF9800", "#8BC34A"]
    scaled_cal = [(u * zoom, v * zoom) for (u, v) in cal_points]

    if len(scaled_cal) >= 2:
        draw.line([scaled_cal[0], scaled_cal[1]], fill="#00BCD4", width=2)
    if len(scaled_cal) >= 3:
        draw.line([scaled_cal[0], scaled_cal[2]], fill="#00BCD4", width=2)

    for idx, (su, sv) in enumerate(scaled_cal):
        r = 6
        c = cal_colors[idx]
        draw.line([(su - 12, sv), (su + 12, sv)], fill=c, width=2)
        draw.line([(su, sv - 12), (su, sv + 12)], fill=c, width=2)
        draw.ellipse([(su - r, sv - r), (su + r, sv + r)], outline="#000000", fill=c, width=2)

        # High-contrast pill behind text label
        label = cal_labels[idx]
        bbox = draw.textbbox((su + 10, sv - 16), label)
        draw.rectangle(
            [bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2],
            fill="#111111",
            outline=c,
            width=1,
        )
        draw.text((su + 10, sv - 16), label, fill="#FFFFFF")

    # Draw extracted dataset points
    for ds_name, ds_info in datasets.items():
        color = ds_info["color"]
        is_active = ds_name == active_dataset
        r = 6 if is_active else 5
        for pt in ds_info["points"]:
            su, sv = pt["u"] * zoom, pt["v"] * zoom
            draw.ellipse(
                [(su - r - 2, sv - r - 2), (su + r + 2, sv + r + 2)],
                fill="#FFFFFF",
                outline="#000000",
                width=1,
            )
            draw.ellipse(
                [(su - r, sv - r), (su + r, sv + r)],
                fill=color,
                outline="#000000",
                width=1,
            )

    return canvas


def build_csv_string(datasets: dict, x_label: str, y_label: str) -> str:
    """Format multi-dataset CSV matching the required 2-header-row layout."""
    output = io.StringIO()
    writer = csv.writer(output)

    ds_names = list(datasets.keys())
    header_row_1 = []
    header_row_2 = []
    for name in ds_names:
        header_row_1.extend([name, ""])
        header_row_2.extend([x_label, y_label])

    writer.writerow(header_row_1)
    writer.writerow(header_row_2)

    max_rows = max((len(datasets[name]["points"]) for name in ds_names), default=0)
    for row_idx in range(max_rows):
        row = []
        for name in ds_names:
            pts = datasets[name]["points"]
            if row_idx < len(pts):
                row.extend([f"{pts[row_idx]['x']:.8g}", f"{pts[row_idx]['y']:.8g}"])
            else:
                row.extend(["", ""])
        writer.writerow(row)

    return output.getvalue()


# --- App Execution ---
init_state()

st.title("NE 111 Plot Digitizer")

with st.sidebar:
    st.header("1. Upload Graph Image")
    uploaded_file = st.file_uploader(
        "Supported: PNG, JPG, GIF, TIFF",
        type=["png", "jpg", "jpeg", "gif", "tiff", "tif"],
    )

    if uploaded_file is not None:
        sig = (uploaded_file.name, uploaded_file.size)
        if st.session_state.file_signature != sig:
            st.session_state.file_signature = sig
            st.session_state.cal_points = []
            st.session_state.phase = "Phase 1: Axis Calibration"
            st.session_state.datasets = {
                "Dataset 1": {"color": PALETTE[0], "points": []}
            }
            st.session_state.active_dataset = "Dataset 1"
            st.session_state.color_idx = 1
            st.session_state.last_click_token = None
            st.session_state.editor_rev += 1

    st.header("2. Axis Settings")
    st.session_state.x_label = st.text_input("X-Axis Label", value=st.session_state.x_label)
    st.session_state.y_label = st.text_input("Y-Axis Label", value=st.session_state.y_label)

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        new_x_scale = st.selectbox(
            "X Scale", ["Linear", "Logarithmic"], index=0 if st.session_state.x_scale == "Linear" else 1
        )
        if new_x_scale != st.session_state.x_scale:
            st.session_state.x_scale = new_x_scale
            if new_x_scale == "Logarithmic":
                if st.session_state.x0 <= 0:
                    st.session_state.x0 = 1.0
                if st.session_state.x1 <= 0 or math.isclose(st.session_state.x1, st.session_state.x0):
                    st.session_state.x1 = st.session_state.x0 * 10.0
            st.rerun()

    with col_s2:
        new_y_scale = st.selectbox(
            "Y Scale", ["Linear", "Logarithmic"], index=0 if st.session_state.y_scale == "Linear" else 1
        )
        if new_y_scale != st.session_state.y_scale:
            st.session_state.y_scale = new_y_scale
            if new_y_scale == "Logarithmic":
                if st.session_state.y0 <= 0:
                    st.session_state.y0 = 1.0
                if st.session_state.y1 <= 0 or math.isclose(st.session_state.y1, st.session_state.y0):
                    st.session_state.y1 = st.session_state.y0 * 10.0
            st.rerun()

    st.subheader("Calibration Reference Values")
    c1, c2 = st.columns(2)
    with c1:
        st.session_state.x0 = st.number_input("Origin X (x₀)", value=float(st.session_state.x0), format="%g")
        st.session_state.y0 = st.number_input("Origin Y (y₀)", value=float(st.session_state.y0), format="%g")
    with c2:
        st.session_state.x1 = st.number_input("X-Ref Value (x₁)", value=float(st.session_state.x1), format="%g")
        st.session_state.y1 = st.number_input("Y-Ref Value (y₁)", value=float(st.session_state.y1), format="%g")

    recompute_all_points()

    if st.button("Reset Calibration Points", use_container_width=True):
        st.session_state.cal_points = []
        st.session_state.phase = "Phase 1: Axis Calibration"
        st.rerun()

    st.header("3. Datasets")
    ds_names = list(st.session_state.datasets.keys())
    if st.session_state.active_dataset not in ds_names:
        st.session_state.active_dataset = ds_names[0]

    st.session_state.active_dataset = st.selectbox(
        "Active Dataset",
        ds_names,
        index=ds_names.index(st.session_state.active_dataset),
    )

    # Rename active dataset (keyed to active_dataset to avoid stale state on switch)
    new_ds_name = st.text_input(
        "Rename Active Dataset",
        value=st.session_state.active_dataset,
        key=f"rename_ds_{st.session_state.active_dataset}",
    )
    if new_ds_name.strip() and new_ds_name != st.session_state.active_dataset:
        if new_ds_name not in st.session_state.datasets:
            updated = {}
            for k, v in st.session_state.datasets.items():
                updated[new_ds_name if k == st.session_state.active_dataset else k] = v
            st.session_state.datasets = updated
            st.session_state.active_dataset = new_ds_name
            st.session_state.editor_rev += 1
            st.rerun()
        else:
            st.warning("A dataset with that name already exists.")

    # Add new dataset
    with st.form("add_dataset_form", clear_on_submit=True):
        next_num = len(st.session_state.datasets) + 1
        add_name = st.text_input("New Dataset Name", value=f"Dataset {next_num}")
        if st.form_submit_button("Add Dataset", use_container_width=True):
            clean_name = add_name.strip()
            if clean_name and clean_name not in st.session_state.datasets:
                color = PALETTE[st.session_state.color_idx % len(PALETTE)]
                st.session_state.color_idx += 1
                st.session_state.datasets[clean_name] = {"color": color, "points": []}
                st.session_state.active_dataset = clean_name
                st.session_state.editor_rev += 1
                st.rerun()

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        if st.button("Undo Last Point", use_container_width=True):
            pts = st.session_state.datasets[st.session_state.active_dataset]["points"]
            if pts:
                pts.pop()
                st.session_state.editor_rev += 1
                st.rerun()
    with col_d2:
        if st.button("Delete Dataset", use_container_width=True):
            if len(st.session_state.datasets) > 1:
                del st.session_state.datasets[st.session_state.active_dataset]
                st.session_state.active_dataset = next(iter(st.session_state.datasets))
                st.session_state.editor_rev += 1
                st.rerun()
            else:
                st.session_state.datasets[st.session_state.active_dataset]["points"] = []
                st.session_state.editor_rev += 1
                st.rerun()

    st.header("4. Export CSV")
    csv_data = build_csv_string(
        st.session_state.datasets,
        st.session_state.x_label,
        st.session_state.y_label,
    )
    st.download_button(
        label="Download CSV",
        data=csv_data,
        file_name="digitized_plot_data.csv",
        mime="text/csv",
        use_container_width=True,
    )

if uploaded_file is None:
    st.info("Upload a graph image (PNG, JPG, GIF, or TIFF) in the sidebar to begin.")
    st.stop()

base_img = load_image(uploaded_file)

# Top control bar: Phase selector, Zoom control, and Dataset legend
top_c1, top_c2, top_c3 = st.columns([2.2, 1.8, 2.5])
with top_c1:
    phase_options = ["Phase 1: Axis Calibration", "Phase 2: Extract Data Points"]
    st.session_state.phase = st.radio(
        "Workflow Phase",
        phase_options,
        index=phase_options.index(st.session_state.phase),
        horizontal=True,
    )
with top_c2:
    zoom = st.slider("Zoom Level", min_value=0.5, max_value=3.5, value=1.0, step=0.25)
with top_c3:
    legend_items = [
        f"<span style='color:{info['color']}; font-weight:bold;'>● {name}</span> ({len(info['points'])})"
        for name, info in st.session_state.datasets.items()
    ]
    st.markdown("**Datasets:** " + " &nbsp;|&nbsp; ".join(legend_items), unsafe_allow_html=True)

# Calibration status banner + quick calibration undo
cal_valid, cal_msg = validate_calibration(
    st.session_state.cal_points,
    st.session_state.x0,
    st.session_state.x1,
    st.session_state.y0,
    st.session_state.y1,
    st.session_state.x_scale,
    st.session_state.y_scale,
)

if st.session_state.phase == "Phase 1: Axis Calibration":
    step_prompts = [
        "Step 1 of 3: Click the **Origin** $(x_0, y_0)$ on the graph.",
        "Step 2 of 3: Click a known point along the **X-Axis** $(x_1, y_0)$.",
        "Step 3 of 3: Click a known point along the **Y-Axis** $(x_0, y_1)$.",
        "Calibration points selected! Switch to **Phase 2: Extract Data Points** or click to re-calibrate.",
    ]
    b_col1, b_col2 = st.columns([4, 1])
    with b_col1:
        st.info(step_prompts[min(len(st.session_state.cal_points), 3)])
    with b_col2:
        if st.session_state.cal_points and st.button("Undo Cal Click", use_container_width=True):
            st.session_state.cal_points.pop()
            st.rerun()
elif not cal_valid:
    st.warning(cal_msg)

# Main workspace: Interactive Image (left) + Live Editable Data Table (right)
col_img, col_table = st.columns([3, 2])

with col_img:
    annotated_img = render_annotated_image(
        base_img,
        zoom,
        st.session_state.cal_points,
        st.session_state.datasets,
        st.session_state.active_dataset,
    )
    coords = streamlit_image_coordinates(annotated_img, key=f"canvas_zoom_{zoom}")

    if coords is not None:
        token = (coords["x"], coords["y"], coords.get("unix_time"), zoom)
        if token != st.session_state.last_click_token:
            st.session_state.last_click_token = token
            u_orig = coords["x"] / zoom
            v_orig = coords["y"] / zoom

            if st.session_state.phase == "Phase 1: Axis Calibration":
                if len(st.session_state.cal_points) >= 3:
                    st.session_state.cal_points = [(u_orig, v_orig)]
                else:
                    st.session_state.cal_points.append((u_orig, v_orig))
                    if len(st.session_state.cal_points) == 3:
                        ok, _ = validate_calibration(
                            st.session_state.cal_points,
                            st.session_state.x0,
                            st.session_state.x1,
                            st.session_state.y0,
                            st.session_state.y1,
                            st.session_state.x_scale,
                            st.session_state.y_scale,
                        )
                        if ok:
                            st.session_state.phase = "Phase 2: Extract Data Points"
                st.rerun()

            elif st.session_state.phase == "Phase 2: Extract Data Points" and cal_valid:
                x_val, y_val = pixel_to_data(
                    u_orig,
                    v_orig,
                    st.session_state.cal_points,
                    st.session_state.x0,
                    st.session_state.x1,
                    st.session_state.y0,
                    st.session_state.y1,
                    st.session_state.x_scale,
                    st.session_state.y_scale,
                )
                st.session_state.datasets[st.session_state.active_dataset]["points"].append(
                    {"u": u_orig, "v": v_orig, "x": x_val, "y": y_val}
                )
                st.session_state.editor_rev += 1
                st.rerun()

with col_table:
    active_ds = st.session_state.active_dataset
    st.subheader(f"Live Table: {active_ds}")
    st.caption("Edit numbers or select row checkboxes + press Delete—graph markers update automatically.")

    current_pts = st.session_state.datasets[active_ds]["points"]
    if current_pts:
        df_current = pd.DataFrame([{"x": p["x"], "y": p["y"]} for p in current_pts])
    else:
        df_current = pd.DataFrame(columns=["x", "y"]).astype(float)

    edited_df = st.data_editor(
        df_current,
        column_config={
            "x": st.column_config.NumberColumn(st.session_state.x_label, format="%.6g"),
            "y": st.column_config.NumberColumn(st.session_state.y_label, format="%.6g"),
        },
        num_rows="dynamic",
        use_container_width=True,
        key=f"editor_{active_ds}_{st.session_state.editor_rev}",
    )

    # Sync edits from the data table back to image pixel coordinates
    if not edited_df.equals(df_current):
        new_points = []
        valid_edit = True
        for idx, row in edited_df.iterrows():
            if pd.isna(row["x"]) or pd.isna(row["y"]):
                continue
            new_x, new_y = float(row["x"]), float(row["y"])
            if (
                idx < len(current_pts)
                and math.isclose(new_x, current_pts[idx]["x"], rel_tol=1e-12, abs_tol=1e-12)
                and math.isclose(new_y, current_pts[idx]["y"], rel_tol=1e-12, abs_tol=1e-12)
            ):
                new_points.append(current_pts[idx])
            elif cal_valid:
                px = data_to_pixel(
                    new_x,
                    new_y,
                    st.session_state.cal_points,
                    st.session_state.x0,
                    st.session_state.x1,
                    st.session_state.y0,
                    st.session_state.y1,
                    st.session_state.x_scale,
                    st.session_state.y_scale,
                )
                if px is None:
                    st.error("Logarithmic axis values must be > 0.")
                    valid_edit = False
                    break
                new_points.append({"u": px[0], "v": px[1], "x": new_x, "y": new_y})

        if valid_edit and new_points != current_pts:
            st.session_state.datasets[active_ds]["points"] = new_points
            st.session_state.editor_rev += 1
            st.rerun()

    st.markdown("**Live Multi-Dataset CSV Output**")
    st.code(csv_data, language="csv")
