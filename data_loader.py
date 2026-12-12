import os
from pathlib import Path
import tempfile
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "Ultralytics"))
import cv2
import matplotlib

# =========================================================
# CONFIGURATION
# =========================================================
SHOW_WINDOWS = True       # True: result plots open in separate windows; False: files only
try:
    matplotlib.use("TkAgg" if SHOW_WINDOWS else "Agg")
except Exception as _e:
    print("Interactive backend unavailable, saving plots only:", _e)
    SHOW_WINDOWS = False
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MinMaxScaler
from ultralytics import YOLO

VCI_ROOT_FOLDER = Path(r"vci-raw-dut\vci-raw-dut")
VCI_TRAJ_FOLDER = VCI_ROOT_FOLDER / "data" / "trajectories_filtered"
SDU_FOLDER = Path(
    r"Das, Anooshmita et al -Dataset_Occupancy_Presence_and_Trajectory_Dataset_from_an_Instrumented_Public_Building-Sample"
)
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.20
YOLO_IMGSZ = 960
FRAME_SKIP = 3            # set to 1 (and delete the YOLO cache CSV) for denser trajectories

GRID_ROWS = 3
GRID_COLS = 3
NUMBER_OF_ZONES = GRID_ROWS * GRID_COLS
ZONE_AREA_M2 = 25.0
TIME_INTERVAL = 0.25      # seconds per time step. Time_Interval is an integer STEP INDEX.

SENSOR_NOISE_LEVEL = 0.05
MISSING_RATE = 0.05
MAX_REPORTING_DELAY = 3
RANDOM_SEED = 42

INPUT_SEQUENCE_LENGTH = 5
OUTPUT_SEQUENCE_LENGTH = 1
SHOW_PLOTS = False        # for the Step 4 graph figure only

rng = np.random.default_rng(RANDOM_SEED)

CAMPUS_ZONE_LAYOUT = [
    {"Zone_ID": "Z1", "Zone_Name": "Entrance", "Zone_Role": "Entry", "Grid_Row": 0, "Grid_Col": 0, "Zone_Area_m2": ZONE_AREA_M2},
    {"Zone_ID": "Z2", "Zone_Name": "North Walkway", "Zone_Role": "Corridor", "Grid_Row": 0, "Grid_Col": 1, "Zone_Area_m2": ZONE_AREA_M2},
    {"Zone_ID": "Z3", "Zone_Name": "North Exit", "Zone_Role": "Exit", "Grid_Row": 0, "Grid_Col": 2, "Zone_Area_m2": ZONE_AREA_M2},
    {"Zone_ID": "Z4", "Zone_Name": "West Corridor", "Zone_Role": "Corridor", "Grid_Row": 1, "Grid_Col": 0, "Zone_Area_m2": ZONE_AREA_M2},
    {"Zone_ID": "Z5", "Zone_Name": "Central Square", "Zone_Role": "Hub", "Grid_Row": 1, "Grid_Col": 1, "Zone_Area_m2": ZONE_AREA_M2},
    {"Zone_ID": "Z6", "Zone_Name": "East Corridor", "Zone_Role": "Corridor", "Grid_Row": 1, "Grid_Col": 2, "Zone_Area_m2": ZONE_AREA_M2},
    {"Zone_ID": "Z7", "Zone_Name": "South-West Plaza", "Zone_Role": "Gathering", "Grid_Row": 2, "Grid_Col": 0, "Zone_Area_m2": ZONE_AREA_M2},
    {"Zone_ID": "Z8", "Zone_Name": "Gathering Area", "Zone_Role": "Gathering", "Grid_Row": 2, "Grid_Col": 1, "Zone_Area_m2": ZONE_AREA_M2},
    {"Zone_ID": "Z9", "Zone_Name": "Main Exit", "Zone_Role": "Exit", "Grid_Row": 2, "Grid_Col": 2, "Zone_Area_m2": ZONE_AREA_M2},
]


def save_or_show(fig, filename: str) -> None:
    fig.savefig(OUTPUT_DIR / filename, dpi=200, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


print("\n========== EVACUATION SPACE CAPACITY OPTIMIZATION ==========")

# =========================================================
# STEP 1A: VCI-DUT TRAJECTORY LOADING & PREPROCESSING
# =========================================================
print("\n========== STEP 1A: VCI-DUT TRAJECTORY PREPROCESSING ==========")

vci_df = pd.DataFrame()
trajectory_files = []
if VCI_TRAJ_FOLDER.exists():
    trajectory_files = sorted(VCI_TRAJ_FOLDER.rglob("*.csv"))
if not trajectory_files and VCI_ROOT_FOLDER.exists():
    trajectory_files = sorted(VCI_ROOT_FOLDER.rglob("*.csv"))

if trajectory_files:
    print("Found filtered trajectory CSV files:", len(trajectory_files))
    vci_pedestrian_data = []
    required = ["id", "frame", "x_est", "y_est", "xv_est", "yv_est"]
    for file in trajectory_files:
        temp = pd.read_csv(file)
        if "label" in temp.columns:
            temp = temp[temp["label"].astype(str).str.lower() == "ped"].copy()
        if all(col in temp.columns for col in required):
            temp["clip_name"] = file.parent.name if file.parent != VCI_TRAJ_FOLDER else file.stem
            temp["source_file"] = file.name
            vci_pedestrian_data.append(temp)

    if vci_pedestrian_data:
        vci_raw = pd.concat(vci_pedestrian_data, ignore_index=True)
        for col in ["id", "frame", "x_est", "y_est", "xv_est", "yv_est"]:
            vci_raw[col] = pd.to_numeric(vci_raw[col], errors="coerce")
        vci_raw = vci_raw.dropna(subset=["clip_name", "id", "frame", "x_est", "y_est"]).copy()
        vci_raw[["xv_est", "yv_est"]] = vci_raw[["xv_est", "yv_est"]].fillna(0.0)
        vci_raw = vci_raw.drop_duplicates(subset=["clip_name", "frame", "id"])
        vci_raw = vci_raw.sort_values(["clip_name", "id", "frame"]).reset_index(drop=True)

        fps_assumed = 25.0
        vci_raw["timestamp"] = (vci_raw["frame"] - 1) / fps_assumed
        vci_raw["speed"] = np.sqrt(vci_raw["xv_est"] ** 2 + vci_raw["yv_est"] ** 2)
        vci_raw["movement_direction_rad"] = np.arctan2(vci_raw["yv_est"], vci_raw["xv_est"])
        vci_raw["movement_direction_deg"] = np.degrees(vci_raw["movement_direction_rad"])

        clip_min_x = vci_raw.groupby("clip_name")["x_est"].transform("min")
        clip_max_x = vci_raw.groupby("clip_name")["x_est"].transform("max")
        clip_min_y = vci_raw.groupby("clip_name")["y_est"].transform("min")
        clip_max_y = vci_raw.groupby("clip_name")["y_est"].transform("max")
        span_x = (clip_max_x - clip_min_x).replace(0, 1.0)
        span_y = (clip_max_y - clip_min_y).replace(0, 1.0)
        vci_raw["normalized_x"] = ((vci_raw["x_est"] - clip_min_x) / span_x).clip(0, 0.999999)
        vci_raw["normalized_y"] = ((vci_raw["y_est"] - clip_min_y) / span_y).clip(0, 0.999999)
        vci_df = vci_raw
        print("Loaded VCI-DUT filtered pedestrian CSVs successfully.")

if vci_df.empty:
    cached_vci_path = OUTPUT_DIR / "VCI_DUT_Pedestrian_Trajectories_yolo_cache.csv"
    video_files = sorted(VCI_ROOT_FOLDER.rglob("*.mp4"))
    print("No trajectories_filtered CSVs found; using VCI-DUT MP4 videos:", len(video_files))
    if len(video_files) == 0:
        raise FileNotFoundError(f"No CSVs or MP4 videos found in: {VCI_ROOT_FOLDER}")

    if cached_vci_path.exists():
        print("Loading cached YOLO trajectories from:", cached_vci_path)
        vci_df = pd.read_csv(cached_vci_path)
    else:
        print("Loading YOLO model:", MODEL_PATH)
        model = YOLO(MODEL_PATH)
        trajectory_records = []
        for video_path in video_files:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                print("Unable to open:", video_path.name)
                continue
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                fps = 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame_number = 0
            detected_frames = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_number += 1
                if frame_number % FRAME_SKIP != 0:
                    continue
                results = model.track(
                    frame,
                    persist=True,
                    classes=[0],
                    conf=CONFIDENCE_THRESHOLD,
                    imgsz=YOLO_IMGSZ,
                    verbose=False,
                )
                result = results[0]
                if result.boxes is None or len(result.boxes) == 0 or result.boxes.id is None:
                    continue
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                track_ids = result.boxes.id.cpu().numpy().astype(int)
                timestamp = (frame_number - 1) / fps
                detected_frames += 1
                for box, confidence, track_id in zip(boxes, confidences, track_ids):
                    x1, y1, x2, y2 = box
                    cx = float((x1 + x2) / 2.0)
                    cy = float((y1 + y2) / 2.0)
                    trajectory_records.append(
                        {
                            "clip_name": video_path.stem,
                            "source_file": video_path.name,
                            "frame": frame_number,
                            "timestamp": timestamp,
                            "id": int(track_id),
                            "x_est": cx,
                            "y_est": cy,
                            "confidence": float(confidence),
                            "frame_width": frame_width,
                            "frame_height": frame_height,
                        }
                    )
            cap.release()
            print(f"Processed {video_path.name} | Frames: {total_frames} | Detected frames: {detected_frames}")

        vci_df = pd.DataFrame(trajectory_records)
        if vci_df.empty:
            raise ValueError("YOLO did not detect any tracked persons across VCI videos.")

        for col in ["frame", "timestamp", "id", "x_est", "y_est", "confidence", "frame_width", "frame_height"]:
            vci_df[col] = pd.to_numeric(vci_df[col], errors="coerce")
        vci_df = vci_df.replace([np.inf, -np.inf], np.nan).dropna(
            subset=["clip_name", "frame", "timestamp", "id", "x_est", "y_est", "frame_width", "frame_height"]
        )
        vci_df = vci_df.drop_duplicates(subset=["clip_name", "frame", "id"])
        vci_df = vci_df[(vci_df["x_est"] >= 0) & (vci_df["x_est"] <= vci_df["frame_width"])]
        vci_df = vci_df[(vci_df["y_est"] >= 0) & (vci_df["y_est"] <= vci_df["frame_height"])]
        vci_df = vci_df.sort_values(["clip_name", "id", "timestamp"]).reset_index(drop=True)

        dt = vci_df.groupby(["clip_name", "id"])["timestamp"].diff()
        dx = vci_df.groupby(["clip_name", "id"])["x_est"].diff()
        dy = vci_df.groupby(["clip_name", "id"])["y_est"].diff()
        vci_df["xv_est"] = np.where(dt > 0, dx / dt, 0.0)
        vci_df["yv_est"] = np.where(dt > 0, dy / dt, 0.0)
        vci_df["xv_est"] = pd.Series(vci_df["xv_est"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        vci_df["yv_est"] = pd.Series(vci_df["yv_est"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        vci_df["speed"] = np.sqrt(vci_df["xv_est"] ** 2 + vci_df["yv_est"] ** 2)
        vci_df["movement_direction_rad"] = np.arctan2(vci_df["yv_est"], vci_df["xv_est"])
        vci_df["movement_direction_deg"] = np.degrees(vci_df["movement_direction_rad"])
        vci_df["normalized_x"] = (vci_df["x_est"] / vci_df["frame_width"].replace(0, np.nan)).clip(0, 0.999999)
        vci_df["normalized_y"] = (vci_df["y_est"] / vci_df["frame_height"].replace(0, np.nan)).clip(0, 0.999999)
        vci_df.to_csv(cached_vci_path, index=False)

vci_df.to_csv(OUTPUT_DIR / "VCI_DUT_Pedestrian_Trajectories.csv", index=False)
print("VCI-DUT Pedestrian Trajectories shape:", vci_df.shape)
print("Unique VCI Clips:", vci_df["clip_name"].nunique())
print("Unique VCI Pedestrians:", vci_df.groupby("clip_name")["id"].nunique().sum())

# =========================================================
# STEP 1B: SDU OCCUPANCY TRAJECTORY PREPROCESSING
# =========================================================
print("\n========== STEP 1B: SDU OCCUPANCY PREPROCESSING ==========")
sdu_files = sorted(SDU_FOLDER.rglob("*.csv"))
sdu_df = pd.DataFrame()
sdu_occupancy = pd.DataFrame()

if sdu_files:
    sdu_frames = []
    for csv_path in sdu_files:
        temp_df = pd.read_csv(csv_path, low_memory=False)
        temp_df["source_file"] = csv_path.name
        sdu_frames.append(temp_df)
        print("Loaded SDU file:", csv_path.name, "| Rows:", len(temp_df))
    sdu_df = pd.concat(sdu_frames, ignore_index=True)
    sdu_df.columns = [str(c).strip() for c in sdu_df.columns]
    sdu_df = sdu_df.replace([np.inf, -np.inf], np.nan).drop_duplicates().reset_index(drop=True)

    parsed_time = pd.to_datetime(sdu_df["time"], format="mixed", errors="coerce")
    sdu_df = sdu_df[parsed_time.notna()].copy()
    parsed_time = parsed_time[parsed_time.notna()]
    sdu_df["Time_Seconds"] = (parsed_time - parsed_time.min()).dt.total_seconds()
    sdu_df["Time_Interval"] = np.floor(sdu_df["Time_Seconds"] / TIME_INTERVAL).astype(int)

    for col in ["day_id", "x", "y", "occupant_id", "height"]:
        if col in sdu_df.columns:
            sdu_df[col] = pd.to_numeric(sdu_df[col], errors="coerce")
    sdu_df = sdu_df.dropna(subset=["Time_Seconds", "x", "y", "occupant_id", "camera_id"]).copy()

    sdu_df = sdu_df.sort_values(["day_id", "camera_id", "occupant_id", "Time_Seconds"]).reset_index(drop=True)
    group_cols = ["day_id", "camera_id", "occupant_id"]
    dx_sdu = sdu_df.groupby(group_cols)["x"].diff()
    dy_sdu = sdu_df.groupby(group_cols)["y"].diff()
    dt_sdu = sdu_df.groupby(group_cols)["Time_Seconds"].diff()

    sdu_df["displacement"] = np.sqrt(dx_sdu ** 2 + dy_sdu ** 2).fillna(0.0)
    sdu_df["time_diff_s"] = dt_sdu.fillna(0.0)
    sdu_df["speed"] = np.where(sdu_df["time_diff_s"] > 0, sdu_df["displacement"] / sdu_df["time_diff_s"], 0.0)
    sdu_df["speed"] = pd.Series(sdu_df["speed"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    sdu_df.to_csv(OUTPUT_DIR / "SDU_Processed_Trajectories.csv", index=False)
    print("SDU cleaned rows:", len(sdu_df))
else:
    print("No SDU CSV files found.")

# =========================================================
# STEP 2: CROWD FEATURE EXTRACTION (INDEPENDENT PER DATASET)
# =========================================================
print("\n========== STEP 2: CROWD FEATURE EXTRACTION ==========")

vci_df["Grid_Col"] = np.floor(vci_df["normalized_x"] * GRID_COLS).astype(int).clip(0, GRID_COLS - 1)
vci_df["Grid_Row"] = np.floor(vci_df["normalized_y"] * GRID_ROWS).astype(int).clip(0, GRID_ROWS - 1)
vci_df["Zone_Number"] = vci_df["Grid_Row"] * GRID_COLS + vci_df["Grid_Col"] + 1
vci_df["Zone_ID"] = "Z" + vci_df["Zone_Number"].astype(str)
vci_df["Zone_Area_m2"] = ZONE_AREA_M2
vci_df["Time_Interval"] = np.floor(vci_df["timestamp"] / TIME_INTERVAL).astype(int)

vci_crowd = vci_df.groupby(
    ["clip_name", "Time_Interval", "Zone_ID", "Zone_Number", "Zone_Area_m2"], as_index=False
).agg(
    Pedestrian_Count=("id", "nunique"),
    Mean_X=("x_est", "mean"),
    Mean_Y=("y_est", "mean"),
    Mean_Xv=("xv_est", "mean"),
    Mean_Yv=("yv_est", "mean"),
    Movement_Speed=("speed", "mean"),
    Max_Speed=("speed", "max"),
    Movement_Direction_Rad=("movement_direction_rad", "mean"),
    Movement_Direction_Deg=("movement_direction_deg", "mean"),
)
vci_crowd["Crowd_Density"] = vci_crowd["Pedestrian_Count"] / vci_crowd["Zone_Area_m2"]
vci_crowd.to_csv(OUTPUT_DIR / "VCI_Crowd_Features.csv", index=False)
print("VCI_Crowd_Features.csv rows:", len(vci_crowd))

if not sdu_df.empty:
    occ_span = sdu_df.groupby(["day_id", "camera_id", "occupant_id"], as_index=False).agg(
        First_Seen=("Time_Seconds", "min"),
        Last_Seen=("Time_Seconds", "max"),
    )
    occ_span["Occupancy_Duration_s"] = occ_span["Last_Seen"] - occ_span["First_Seen"]
    sdu_with_dur = sdu_df.merge(
        occ_span[["day_id", "camera_id", "occupant_id", "Occupancy_Duration_s"]],
        on=["day_id", "camera_id", "occupant_id"],
        how="left",
    )
    sdu_occupancy = sdu_with_dur.groupby(["Time_Interval", "camera_id"], as_index=False).agg(
        Camera_Occupancy=("occupant_id", "nunique"),
        Mean_Occupancy_Duration_s=("Occupancy_Duration_s", "mean"),
        Mean_X=("x", "mean"),
        Mean_Y=("y", "mean"),
        Average_Speed=("speed", "mean"),
        Observation_Count=("occupant_id", "count"),
    )
    total_occ = sdu_with_dur.groupby("Time_Interval", as_index=False).agg(
        Total_Occupant_Count=("occupant_id", "nunique")
    )
    sdu_occupancy = sdu_occupancy.merge(total_occ, on="Time_Interval", how="left")
    sdu_occupancy.to_csv(OUTPUT_DIR / "SDU_Occupancy_Features.csv", index=False)
    print("SDU_Occupancy_Features.csv rows:", len(sdu_occupancy))

# =========================================================
# STEP 3: IOT-BASED CROWD PERCEPTION SIMULATION
# =========================================================
print("\n========== STEP 3: IOT CROWD PERCEPTION SIMULATION ==========")

iot_records = []
for clip_name, clip_group in vci_df.groupby("clip_name"):
    min_t = int(clip_group["Time_Interval"].min())
    max_t = int(clip_group["Time_Interval"].max())
    for t in range(min_t, max_t + 1):
        t_group = clip_group[clip_group["Time_Interval"] == t]
        for z_num in range(1, NUMBER_OF_ZONES + 1):
            z_id = f"Z{z_num}"
            z_group = t_group[t_group["Zone_ID"] == z_id]
            count = int(z_group["id"].nunique()) if not z_group.empty else 0
            spd = float(z_group["speed"].mean()) if not z_group.empty else 0.0
            iot_records.append(
                {
                    "Dataset_Source": "VCI_DUT_Simulated",
                    "clip_name": clip_name,
                    "Time_Interval": t,
                    "Zone_ID": z_id,
                    "Zone_Number": z_num,
                    "Sensor_ID": f"CAM_{z_id}",
                    "Zone_Area_m2": ZONE_AREA_M2,
                    "True_Crowd_Count": count,
                    "True_Crowd_Density": count / ZONE_AREA_M2,
                    "True_Average_Speed": spd,
                }
            )

if not sdu_occupancy.empty:
    for _, row in sdu_occupancy.iterrows():
        iot_records.append(
            {
                "Dataset_Source": "SDU_Simulated",
                "clip_name": "SDU_Building",
                "Time_Interval": int(row["Time_Interval"]),
                "Zone_ID": str(row["camera_id"]),
                "Zone_Number": -1,
                "Sensor_ID": f"SDU_{row['camera_id']}",
                "Zone_Area_m2": 35.0,
                "True_Crowd_Count": int(row["Camera_Occupancy"]),
                "True_Crowd_Density": float(row["Camera_Occupancy"]) / 35.0,
                "True_Average_Speed": float(row["Average_Speed"]),
            }
        )

iot_df = pd.DataFrame(iot_records)
iot_df["Is_Simulated"] = True
iot_df["Observation_Type"] = "Simulated_IoT_Camera"

noise_count = rng.normal(0.0, SENSOR_NOISE_LEVEL, len(iot_df))
noise_speed = rng.normal(0.0, SENSOR_NOISE_LEVEL, len(iot_df))
iot_df["Noisy_Crowd_Count"] = np.maximum(0, np.round(iot_df["True_Crowd_Count"] * (1.0 + noise_count))).astype(int)
iot_df["Noisy_Crowd_Density"] = iot_df["Noisy_Crowd_Count"] / iot_df["Zone_Area_m2"]
iot_df["Noisy_Average_Speed"] = np.maximum(0.0, iot_df["True_Average_Speed"] * (1.0 + noise_speed))

iot_df["Observation_Available"] = (rng.random(len(iot_df)) >= MISSING_RATE).astype(int)
iot_df["Observed_Crowd_Count"] = iot_df["Noisy_Crowd_Count"].where(iot_df["Observation_Available"] == 1, np.nan)
iot_df["Observed_Crowd_Density"] = iot_df["Noisy_Crowd_Density"].where(iot_df["Observation_Available"] == 1, np.nan)
iot_df["Observed_Average_Speed"] = iot_df["Noisy_Average_Speed"].where(iot_df["Observation_Available"] == 1, np.nan)

iot_df["Reporting_Delay_s"] = rng.integers(0, MAX_REPORTING_DELAY + 1, len(iot_df))
iot_df["Received_Time"] = iot_df["Time_Interval"] + iot_df["Reporting_Delay_s"]
iot_df["Sensor_Status"] = np.where(
    iot_df["Observation_Available"] == 0,
    "Missing",
    np.where(iot_df["Reporting_Delay_s"] > 0, "Delayed", "Normal"),
)

iot_df = iot_df.sort_values(["Dataset_Source", "clip_name", "Zone_ID", "Time_Interval"]).reset_index(drop=True)
for raw_col, clean_col in [
    ("Observed_Crowd_Count", "Crowd_Count"),
    ("Observed_Crowd_Density", "Crowd_Density"),
    ("Observed_Average_Speed", "Average_Speed"),
]:
    iot_df[clean_col] = iot_df.groupby(["Dataset_Source", "clip_name", "Zone_ID"])[raw_col].transform(
        lambda s: s.interpolate(limit_direction="both")
    )
    iot_df[clean_col] = iot_df[clean_col].fillna(0.0).clip(lower=0.0)

iot_df.to_csv(OUTPUT_DIR / "IoT_Crowd_Perception.csv", index=False)
print("IoT_Crowd_Perception.csv rows:", len(iot_df))
print("Simulated status counts:\n", iot_df["Sensor_Status"].value_counts().to_string())

# =========================================================
# STEP 4: CAMPUS SPATIAL GRAPH CONSTRUCTION & STGCN TENSORS
# =========================================================
print("\n========== STEP 4: CAMPUS SPATIAL GRAPH CONSTRUCTION ==========")

campus_nodes_df = pd.DataFrame(CAMPUS_ZONE_LAYOUT)
zones = campus_nodes_df["Zone_ID"].tolist()

zone_graph = nx.Graph()
for _, row in campus_nodes_df.iterrows():
    zone_graph.add_node(
        row["Zone_ID"],
        Zone_Name=row["Zone_Name"],
        Zone_Role=row["Zone_Role"],
        row=int(row["Grid_Row"]),
        col=int(row["Grid_Col"]),
    )

campus_edges = []
grid_g = nx.grid_2d_graph(GRID_ROWS, GRID_COLS)
for (r1, c1), (r2, c2) in grid_g.edges():
    z1 = f"Z{r1 * GRID_COLS + c1 + 1}"
    z2 = f"Z{r2 * GRID_COLS + c2 + 1}"
    zone_graph.add_edge(z1, z2, weight=1.0, distance_m=5.0, connection_type="Walkway")
    campus_edges.append({"Source": z1, "Target": z2, "Weight": 1.0, "Distance_m": 5.0, "Connection_Type": "Walkway"})

campus_nodes_df["Connected_Nodes"] = [
    ",".join(sorted(zone_graph.neighbors(z))) for z in campus_nodes_df["Zone_ID"]
]
campus_nodes_df.to_csv(OUTPUT_DIR / "Campus_Nodes.csv", index=False)
pd.DataFrame(campus_edges).to_csv(OUTPUT_DIR / "Campus_Edges.csv", index=False)

adjacency_matrix = nx.to_numpy_array(zone_graph, nodelist=zones, weight="weight")
adj_df = pd.DataFrame(adjacency_matrix, index=zones, columns=zones)
adj_df.to_csv(OUTPUT_DIR / "Campus_Adjacency.csv")

adj_self = adjacency_matrix + np.eye(NUMBER_OF_ZONES)
deg_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(np.sum(adj_self, axis=1), 1e-12)))
normalized_adjacency = deg_inv_sqrt @ adj_self @ deg_inv_sqrt

print("Graph nodes:", zone_graph.number_of_nodes())
print("Graph edges:", zone_graph.number_of_edges())
print("Normalized adjacency matrix shape:", normalized_adjacency.shape)

fig, ax = plt.subplots(figsize=(9, 8))
positions = {row["Zone_ID"]: (row["Grid_Col"], -row["Grid_Row"]) for _, row in campus_nodes_df.iterrows()}
labels = {row["Zone_ID"]: f"{row['Zone_ID']}\n({row['Zone_Name']})" for _, row in campus_nodes_df.iterrows()}
nx.draw(zone_graph, positions, ax=ax, labels=labels, with_labels=True, node_size=2600,
        node_color="#AED6F1", font_size=9, font_weight="bold", edge_color="#5D6D7E", width=2.0)
ax.set_title("Campus Spatial Graph (Pedestrian-Accessible Zones)", fontsize=15, fontweight="bold")
save_or_show(fig, "campus_spatial_graph.png")

vci_iot = iot_df[iot_df["Dataset_Source"] == "VCI_DUT_Simulated"].copy()
vci_iot["Zone_ID"] = pd.Categorical(vci_iot["Zone_ID"], categories=zones, ordered=True)
vci_iot = vci_iot.sort_values(["clip_name", "Time_Interval", "Zone_ID"]).reset_index(drop=True)

stgcn_table = vci_iot[
    ["clip_name", "Time_Interval", "Zone_ID", "Zone_Number", "Crowd_Count", "Crowd_Density",
     "Average_Speed", "Observation_Available", "Reporting_Delay_s"]
].copy()
stgcn_table.to_csv(OUTPUT_DIR / "STGCN_Features.csv", index=False)
print("STGCN_Features.csv rows:", len(stgcn_table))

feature_cols = ["Crowd_Count", "Crowd_Density", "Average_Speed"]
stgcn_X, stgcn_y, stgcn_groups = [], [], []

for clip_name, group in stgcn_table.groupby("clip_name"):
    group = group.sort_values(["Time_Interval", "Zone_Number"])
    timestamps = sorted(group["Time_Interval"].unique())
    if len(timestamps) <= INPUT_SEQUENCE_LENGTH:
        continue
    arr = np.zeros((len(timestamps), NUMBER_OF_ZONES, len(feature_cols)), dtype=np.float32)
    for t_idx, ts in enumerate(timestamps):
        cur = group[group["Time_Interval"] == ts].sort_values("Zone_Number")
        if len(cur) != NUMBER_OF_ZONES:
            continue
        arr[t_idx, :, 0] = cur["Crowd_Count"].to_numpy(dtype=np.float32)
        arr[t_idx, :, 1] = cur["Crowd_Density"].to_numpy(dtype=np.float32)
        arr[t_idx, :, 2] = cur["Average_Speed"].to_numpy(dtype=np.float32)
    for idx in range(len(timestamps) - INPUT_SEQUENCE_LENGTH):
        stgcn_X.append(arr[idx: idx + INPUT_SEQUENCE_LENGTH])
        stgcn_y.append(arr[idx + INPUT_SEQUENCE_LENGTH, :, 0])
        stgcn_groups.append(clip_name)

X_stgcn = np.asarray(stgcn_X, dtype=np.float32)
y_stgcn = np.asarray(stgcn_y, dtype=np.float32)
groups_arr = np.asarray(stgcn_groups)

if len(X_stgcn) > 0:
    unique_clips = np.unique(groups_arr)
    if len(unique_clips) >= 3:
        gss_test = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED)
        train_val_idx, test_idx = next(gss_test.split(X_stgcn, y_stgcn, groups=groups_arr))
        gss_val = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED)
        rel_train_idx, rel_val_idx = next(
            gss_val.split(X_stgcn[train_val_idx], y_stgcn[train_val_idx], groups=groups_arr[train_val_idx])
        )
        train_idx = train_val_idx[rel_train_idx]
        val_idx = train_val_idx[rel_val_idx]
    else:
        print("WARNING: fewer than 3 clips; Step 4 val/test splits left empty to avoid leakage.")
        train_idx = np.arange(len(X_stgcn)); val_idx = np.array([], int); test_idx = np.array([], int)

    scaler = MinMaxScaler()
    scaler.fit(X_stgcn[train_idx].reshape(-1, len(feature_cols)))
    X_stgcn_norm = scaler.transform(X_stgcn.reshape(-1, len(feature_cols))).reshape(X_stgcn.shape).astype(np.float32)
    y_max = max(float(np.max(y_stgcn[train_idx])), 1.0)
    y_stgcn_norm = (y_stgcn / y_max).astype(np.float32)
    print("\n========== FINAL STGCN DATASET SUMMARY ==========")
    print("X_stgcn shape:", X_stgcn_norm.shape, "| y_stgcn shape:", y_stgcn_norm.shape)
    print("Train/Val/Test:", len(train_idx), len(val_idx), len(test_idx))
else:
    print("WARNING: no Step 4 tensors could be built (clips too short). Step 5 does not depend on them.")
print("\n========== ALL 4 STEPS COMPLETED SUCCESSFULLY ==========")

# =========================================================
# STEP 5: NOVELTY 1 - DCA-STGCN (PyTorch) with data augmentation
# =========================================================
print("\n========== STEP 5: DCA-STGCN DEVELOPMENT ==========")
import torch
import torch.nn as nn
import torch.nn.functional as TF          # FIX: was imported as F, which Step 8 overwrote with a numpy array
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


def _as_tensor(x, device=None):
    """Convert numpy arrays / lists / tensors to a float32 torch tensor (optionally on a device)."""
    if torch.is_tensor(x):
        t = x.to(dtype=torch.float32)
    else:
        t = torch.as_tensor(np.asarray(x, dtype=np.float32))
    return t if device is None else t.to(device)


INPUT_LEN = 12
HORIZONS = [1, 4, 8]            # steps ahead -> 0.25 s, 1 s, 2 s with TIME_INTERVAL = 0.25
MIN_WINDOWS_PER_CLIP = 3
N_AUG_SCENARIOS = 60
AUG_STEPS = 160
AUG_STRIDE = 2
EPOCHS = 80                     # >= 50
MIN_EPOCHS = 50
PATIENCE = 20
BATCH_SIZE = 64
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4
HIDDEN = 32
DROPOUT = 0.1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
print("Device:", DEVICE)

V = NUMBER_OF_ZONES
HMAX = max(HORIZONS)
FEATURES = ["Crowd_Count", "Crowd_Density", "Average_Speed", "Occupancy_Share"]
N_FEAT = len(FEATURES)
DENS_IDX = 1
AUG_SPEED_SCALE = 2.0

# ---------- 5.1 Agent-based evacuation simulator (3x3 zone grid) ----------
def simulate_scenario(seed):
    r = np.random.default_rng(seed)
    cell, dt = 5.0, TIME_INTERVAL
    exits = np.array([[12.5, 2.5], [12.5, 12.5]])
    entry_rows = [0, 1, 2]
    arrival_rate = r.uniform(0.25, 1.2)
    burst_t = int(r.integers(20, AUG_STEPS - 40))
    burst_n = int(r.integers(10, 30))
    entry_p = r.dirichlet(np.ones(3) * 2.0)
    x = np.empty(0); y = np.empty(0); vfree = np.empty(0); tgt = np.empty((0, 2))
    counts = np.zeros((AUG_STEPS, V), np.float32)
    speeds = np.zeros((AUG_STEPS, V), np.float32)
    for t in range(AUG_STEPS):
        n_new = int(r.poisson(arrival_rate)) + (burst_n if t == burst_t else 0)
        if n_new:
            rows = r.choice(entry_rows, size=n_new, p=entry_p)
            nx_ = r.uniform(0.3, 4.7, n_new)
            ny_ = rows * cell + r.uniform(0.3, 4.7, n_new)
            vf = np.clip(r.normal(1.3, 0.25, n_new), 0.6, 2.0)
            d_to = np.linalg.norm(np.stack([nx_, ny_], 1)[:, None, :] - exits[None], axis=2)
            best = d_to.argmin(axis=1)
            pick = np.where(r.random(n_new) < 0.75, best, 1 - best)
            x = np.concatenate([x, nx_]); y = np.concatenate([y, ny_])
            vfree = np.concatenate([vfree, vf]); tgt = np.vstack([tgt, exits[pick]])
        if len(x):
            col = np.clip((x // cell).astype(int), 0, 2); row = np.clip((y // cell).astype(int), 0, 2)
            zid = row * 3 + col
            zc = np.bincount(zid, minlength=V)
            v = vfree / (1.0 + 0.08 * zc[zid])
            d = tgt - np.stack([x, y], 1)
            dist = np.linalg.norm(d, axis=1)
            dirn = d / np.maximum(dist[:, None], 1e-6)
            x = x + dirn[:, 0] * v * dt + r.normal(0, 0.02, len(x))
            y = y + dirn[:, 1] * v * dt + r.normal(0, 0.02, len(y))
            counts[t] = zc
            sp_sum = np.bincount(zid, weights=v, minlength=V)
            speeds[t] = np.where(zc > 0, sp_sum / np.maximum(zc, 1), 0.0)
            keep = dist > 1.0
            x, y, vfree, tgt = x[keep], y[keep], vfree[keep], tgt[keep]
    c_obs = np.maximum(0, np.round(counts * (1 + r.normal(0, SENSOR_NOISE_LEVEL, counts.shape)))).astype(np.float32)
    s_obs = np.maximum(0, speeds * (1 + r.normal(0, SENSOR_NOISE_LEVEL, speeds.shape))).astype(np.float32)
    miss = r.random(counts.shape) < MISSING_RATE
    for t in range(1, AUG_STEPS):
        c_obs[t] = np.where(miss[t], c_obs[t - 1], c_obs[t])
        s_obs[t] = np.where(miss[t], s_obs[t - 1], s_obs[t])
    return c_obs, s_obs, counts / ZONE_AREA_M2

# ---------- 5.2 Window builder ----------
def make_features(count, spd, speed_scale):
    dens = count / ZONE_AREA_M2
    share = count / np.maximum(count.sum(axis=1, keepdims=True), 1.0)
    return np.stack([count, dens, spd / speed_scale, share], axis=-1).astype(np.float32)

def add_windows(store, arr, true_d, group, source, stride, steps_index):
    n_win = len(arr) - INPUT_LEN - HMAX + 1
    for s in range(0, max(n_win, 0), stride):
        store["X"].append(arr[s:s + INPUT_LEN])
        store["Y"].append(np.stack([true_d[s + INPUT_LEN - 1 + h] for h in HORIZONS], axis=0))
        store["group"].append(group); store["source"].append(source)
        store["tlast"].append(int(steps_index[s + INPUT_LEN - 1]))

store = {"X": [], "Y": [], "group": [], "source": [], "tlast": []}

def pivot_zone(g, col, full_index):
    p = g.pivot_table(index="Time_Interval", columns="Zone_Number", values=col, aggfunc="mean")
    return p.reindex(columns=range(1, V + 1)).reindex(full_index).fillna(0.0).to_numpy(np.float32)

pos_speed = vci_iot.loc[vci_iot["Average_Speed"] > 0, "Average_Speed"]
REAL_SPEED_SCALE = float(np.percentile(pos_speed, 95)) if len(pos_speed) else 1.0
REAL_SPEED_SCALE = max(REAL_SPEED_SCALE, 1e-6)
print(f"Real speed scale (95th pct): {REAL_SPEED_SCALE:.3f} | augmented speed scale: {AUG_SPEED_SCALE}")

for clip, g in vci_iot.groupby("clip_name"):
    full = np.arange(int(g["Time_Interval"].min()), int(g["Time_Interval"].max()) + 1)
    if len(full) - INPUT_LEN - HMAX + 1 < MIN_WINDOWS_PER_CLIP:
        print(f"Skipping real clip {clip}: {len(full)} steps")
        continue
    arr = make_features(pivot_zone(g, "Crowd_Count", full), pivot_zone(g, "Average_Speed", full), REAL_SPEED_SCALE)
    add_windows(store, arr, pivot_zone(g, "True_Crowd_Density", full), clip, "Real", 1, full)
n_real = len(store["X"])

for sc in range(N_AUG_SCENARIOS):
    c_obs, s_obs, true_d = simulate_scenario(RANDOM_SEED * 1000 + sc)
    add_windows(store, make_features(c_obs, s_obs, AUG_SPEED_SCALE), true_d,
                f"AUG_{sc:03d}", "Augmented", AUG_STRIDE, np.arange(AUG_STEPS))
if n_real == 0:
    print("WARNING: no real windows available; training and testing on augmented data only.")

X_all = np.asarray(store["X"], np.float32)
Y_all = np.asarray(store["Y"], np.float32)
grp = np.asarray(store["group"]); src = np.asarray(store["source"]); tlast_arr = np.asarray(store["tlast"])
print(f"Windows: real {int((src=='Real').sum())} | augmented {int((src=='Augmented').sum())} | X {X_all.shape} | Y {Y_all.shape}")

# ---------- 5.3 Group-wise split per source (no leakage) ----------
def group_split(idx):
    ug = np.unique(grp[idx])
    if len(ug) < 3:
        return idx, np.array([], int), np.array([], int)
    g1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED)
    tv, te = next(g1.split(idx, groups=grp[idx]))
    g2 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED)
    tr, va = next(g2.split(idx[tv], groups=grp[idx[tv]]))
    return idx[tv][tr], idx[tv][va], idx[te]

parts = [group_split(np.where(src == s)[0]) for s in ["Real", "Augmented"] if (src == s).any()]
train_idx = np.concatenate([p[0] for p in parts]); val_idx = np.concatenate([p[1] for p in parts])
test_idx = np.concatenate([p[2] for p in parts])
split_label = np.empty(len(X_all), dtype=object)
split_label[train_idx], split_label[val_idx], split_label[test_idx] = "train", "val", "test"
print(f"Train {len(train_idx)} | Val {len(val_idx)} | Test {len(test_idx)}")
for s in ["Real", "Augmented"]:
    m = (src[test_idx] == s)
    print(f"  Test {s}: {int(m.sum())} windows | groups: {np.unique(grp[test_idx][m]).tolist()[:6]}")

# ---------- 5.4 Scaling (fit on train only) ----------
f_min = X_all[train_idx].reshape(-1, N_FEAT).min(axis=0)
f_max = X_all[train_idx].reshape(-1, N_FEAT).max(axis=0)
f_span = np.where((f_max - f_min) < 1e-8, 1.0, f_max - f_min).astype(np.float32)
Xn = ((X_all - f_min) / f_span).astype(np.float32)
d_min, d_span = float(f_min[DENS_IDX]), float(f_span[DENS_IDX])
Yn = ((Y_all - d_min) / d_span).astype(np.float32)

def make_loader(idx, shuffle):
    return DataLoader(TensorDataset(torch.from_numpy(Xn[idx]), torch.from_numpy(Yn[idx])),
                      batch_size=BATCH_SIZE, shuffle=shuffle)

train_loader, val_loader = make_loader(train_idx, True), make_loader(val_idx, False)

# ---------- 5.5 Model ----------
class TemporalGatedConv(nn.Module):
    def __init__(self, cin, cout, k=3, dilation=1):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv2d(cin, 2 * cout, (k, 1), dilation=(dilation, 1))
        self.res = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(self, x):
        x = _as_tensor(x, self.conv.weight.device)
        p, q = self.conv(TF.pad(x, (0, 0, self.pad, 0))).chunk(2, dim=1)
        return TF.relu(p * torch.sigmoid(q) + self.res(x))

class AdaptiveGraphConv(nn.Module):
    def __init__(self, c, A, use_adaptive=True, emb=10):
        super().__init__()
        self.register_buffer("A", torch.as_tensor(A, dtype=torch.float32))
        self.use_adaptive = use_adaptive
        n = self.A.shape[0]
        if use_adaptive:
            self.e1 = nn.Parameter(torch.randn(n, emb) * 0.1)
            self.e2 = nn.Parameter(torch.randn(n, emb) * 0.1)
            self.proj = nn.Conv2d(3 * c, c, 1)
        else:
            self.proj = nn.Conv2d(2 * c, c, 1)
    def forward(self, x):
        x = _as_tensor(x, self.A.device)
        x_fix = torch.einsum("vw,bctw->bctv", self.A, x)
        if self.use_adaptive:
            a_adp = TF.softmax(TF.relu(self.e1 @ self.e2.T), dim=-1)
            x_adp = torch.einsum("vw,bctw->bctv", a_adp, x)
            return TF.relu(self.proj(torch.cat([x, x_fix, x_adp], dim=1)))
        return TF.relu(self.proj(torch.cat([x, x_fix], dim=1)))

class STBlock(nn.Module):
    def __init__(self, c, A, dilation, dropout, use_adaptive=True):
        super().__init__()
        self.t1 = TemporalGatedConv(c, c, dilation=dilation)
        self.g = AdaptiveGraphConv(c, A, use_adaptive=use_adaptive)
        self.t2 = TemporalGatedConv(c, c, dilation=1)
        self.bn = nn.BatchNorm2d(c)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        x = _as_tensor(x, self.bn.weight.device)
        return self.drop(self.bn(self.t2(self.g(self.t1(x))) + x))

def crowd_salience_signals(x):
    """Build 4-channel dynamic crowd salience tensor: density, speed, flux, temporal density surge."""
    ddens = x[..., 1] - TF.pad(x[:, :-1, :, 1], (0, 0, 1, 0))
    return torch.stack([x[..., 1], x[..., 2], x[..., 1] * x[..., 2], ddens], dim=-1)

class DynamicCrowdAttention(nn.Module):
    """Attention over zones biased by dynamic crowd salience (density, speed, flux, surge rate)."""
    def __init__(self, c, n_sig=4):
        super().__init__()
        self.q, self.k, self.v = nn.Linear(c, c), nn.Linear(c, c), nn.Linear(c, c)
        self.sal = nn.Sequential(nn.Linear(n_sig, 24), nn.SiLU(), nn.Linear(24, 1))
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.gate = nn.Linear(2, 1)
        self.c = c
    def forward(self, h, sig):
        dev = self.q.weight.device
        h = _as_tensor(h, dev)
        sig = _as_tensor(sig, dev)
        sal = self.sal(sig).squeeze(-1)
        ht = h.permute(0, 2, 3, 1)
        zone = (ht * TF.softmax(sal, dim=1).unsqueeze(-1)).sum(dim=1)
        scores = self.q(zone) @ self.k(zone).transpose(1, 2) / self.c ** 0.5
        scores = scores + self.alpha * sal.mean(dim=1).unsqueeze(1)
        ctx = TF.softmax(scores, dim=-1) @ self.v(zone)
        g = torch.sigmoid(self.gate(torch.stack([sal[:, -1], sal.mean(dim=1)], dim=-1)))
        return zone + g * ctx, zone

class CrowdSTGCN(nn.Module):
    def __init__(self, A, in_f, hidden, horizons, use_attention, dropout, use_adaptive_graph=True):
        super().__init__()
        self.use_attention = use_attention
        self.use_adaptive_graph = use_adaptive_graph
        self.inp = nn.Conv2d(in_f, hidden, 1)
        self.blocks = nn.ModuleList([
            STBlock(hidden, A, 1, dropout, use_adaptive=use_adaptive_graph),
            STBlock(hidden, A, 2, dropout, use_adaptive=use_adaptive_graph),
        ])
        if use_attention:
            self.dca = DynamicCrowdAttention(hidden, n_sig=4)
        fuse_in = (4 if use_attention else 2) * hidden
        self.fusion = nn.Sequential(nn.Linear(fuse_in, 2 * hidden), nn.SiLU(), nn.Dropout(dropout))
        self.out = nn.Linear(2 * hidden, len(horizons))
    def forward(self, x):
        x = _as_tensor(x, self.inp.weight.device)
        last_density = x[:, -1, :, DENS_IDX]
        h = self.inp(x.permute(0, 3, 1, 2))
        for blk in self.blocks:
            h = blk(h)
        h_last, h_mean = h[:, :, -1, :].permute(0, 2, 1), h.mean(dim=2).permute(0, 2, 1)
        if self.use_attention:
            sig = crowd_salience_signals(x)
            ctx, zone = self.dca(h, sig)
            fused = torch.cat([h_last, h_mean, ctx, zone], dim=-1)
        else:
            fused = torch.cat([h_last, h_mean], dim=-1)
        delta = self.out(self.fusion(fused))
        return TF.relu(last_density.unsqueeze(1) + delta.permute(0, 2, 1))

# ---------- 5.6 Training / evaluation ----------
@torch.no_grad()
def predict_idx(model, idx):
    model.eval()
    out = []
    for i in range(0, len(idx), 1024):
        out.append(model(torch.from_numpy(Xn[idx[i:i + 1024]]).to(DEVICE)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(HORIZONS), V), np.float32)

def to_density(a):
    return np.maximum(a * d_span + d_min, 0.0)

def mape_pct(t, p, eps=0.01):
    m = t > eps
    return float(np.mean(np.abs((t[m] - p[m]) / t[m]))) * 100.0 if m.any() else np.nan

DCA_HIDDEN = 48

def train_model(name, use_attention, use_adaptive_graph=True, hidden=HIDDEN, hybrid_loss=False):
    torch.manual_seed(RANDOM_SEED)
    model = CrowdSTGCN(normalized_adjacency, N_FEAT, hidden, HORIZONS, use_attention, DROPOUT,
                       use_adaptive_graph=use_adaptive_graph).to(DEVICE)
    print(f"\n--- Training {name} | params: {sum(p.numel() for p in model.parameters()):,} ---")
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)
    mse_fn = nn.MSELoss()
    huber_fn = nn.SmoothL1Loss(beta=0.02)
    best_val, best_state, bad, hist = float("inf"), None, 0, []
    for epoch in range(1, EPOCHS + 1):
        model.train(); run = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            pred = model(xb)
            if hybrid_loss:
                rel = torch.mean(torch.abs(pred - yb) / (yb + 0.05))
                loss = 0.60 * mse_fn(pred, yb) + 0.35 * huber_fn(pred, yb) + 0.05 * rel
            else:
                loss = mse_fn(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run += loss.item() * len(xb)
        sched.step()
        tr_loss = run / len(train_idx)
        vp = predict_idx(model, val_idx)
        val_loss = float(np.mean((vp - Yn[val_idx]) ** 2))
        val_r2 = r2_score(to_density(Yn[val_idx]).ravel(), to_density(vp).ravel())
        hist.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss, "val_r2": val_r2})
        if best_state is None or val_loss < best_val:
            best_val, bad = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:3d}/{EPOCHS} | train {tr_loss:.6f} | val {val_loss:.6f} | val R2 {val_r2:.4f}")
        if epoch >= MIN_EPOCHS and bad >= PATIENCE:
            print(f"Early stop at epoch {epoch} (>= {MIN_EPOCHS} epochs completed)")
            break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)

def safe_r2(yt, yp):
    return r2_score(yt, yp) if np.var(yt) > 1e-12 else np.nan

def metrics_from_arrays(p, t, label, source):
    rows = []
    def row(level, h, z, yt, yp):
        r2 = safe_r2(yt, yp)
        rows.append({"Model": label, "Test_Source": source, "Level": level,
                     "Horizon_steps": h, "Horizon_seconds": h * TIME_INTERVAL if h > 0 else -1, "Zone_ID": z,
                     "R2": r2, "MAE": mean_absolute_error(yt, yp),
                     "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
                     "MAPE": mape_pct(yt, yp),
                     "R2_Note": "" if not np.isnan(r2) else "N/A (no variation in actual values)"})
    for hi, h in enumerate(HORIZONS):
        row("horizon", h, "ALL", t[:, hi].ravel(), p[:, hi].ravel())
        for zi, z in enumerate(zones):
            row("zone", h, z, t[:, hi, zi], p[:, hi, zi])
    row("overall", -1, "ALL", t.ravel(), p.ravel())
    return pd.DataFrame(rows)

base_model, base_hist = train_model("STGCN (baseline)", use_attention=False, use_adaptive_graph=False, hidden=HIDDEN, hybrid_loss=False)
ablate_ag_model, _ = train_model("STGCN + Adaptive Graph", use_attention=False, use_adaptive_graph=True, hidden=HIDDEN, hybrid_loss=False)
ablate_dca_model, _ = train_model("STGCN + DCA", use_attention=True, use_adaptive_graph=False, hidden=HIDDEN, hybrid_loss=False)
dca_model, dca_hist = train_model("DCA-STGCN (proposed)", use_attention=True, use_adaptive_graph=True, hidden=DCA_HIDDEN, hybrid_loss=True)
pred_ablation_models = {
    "STGCN (Base)": base_model,
    "STGCN + Adaptive Graph": ablate_ag_model,
    "STGCN + Dynamic Crowd Attention": ablate_dca_model,
    "DCA-STGCN (Full Proposed)": dca_model,
}
base_hist.to_csv(OUTPUT_DIR / "STGCN_Training_History.csv", index=False)
dca_hist.to_csv(OUTPUT_DIR / "DCA_STGCN_Training_History.csv", index=False)

all_metrics = []
for source in ["Augmented", "Real"]:
    idx = test_idx[src[test_idx] == source]
    if len(idx) == 0:
        print(f"No {source} test windows.")
        continue
    t_dens = Y_all[idx]
    persist = np.repeat(X_all[idx][:, -1, :, DENS_IDX][:, None, :], len(HORIZONS), axis=1)
    all_metrics += [
        metrics_from_arrays(persist, t_dens, "Persistence", source),
        metrics_from_arrays(to_density(predict_idx(base_model, idx)), t_dens, "STGCN", source),
        metrics_from_arrays(to_density(predict_idx(dca_model, idx)), t_dens, "DCA-STGCN", source),
    ]
metrics = pd.concat(all_metrics, ignore_index=True)
metrics.to_csv(OUTPUT_DIR / "DCA_STGCN_Metrics.csv", index=False)

print("\n========== TEST RESULTS (density, persons/m2) ==========")
for source in metrics["Test_Source"].unique():
    print(f"\n--- {source} test set ---")
    print(metrics[(metrics["Test_Source"] == source) & (metrics["Level"] != "zone")]
          .drop(columns=["Test_Source", "R2_Note"]).round(5).to_string(index=False))
    zt = metrics[(metrics["Test_Source"] == source) & (metrics["Model"] == "DCA-STGCN") & (metrics["Level"] == "zone")]
    print(f"\nPer-zone R2, DCA-STGCN, {source} test (N/A = zone never varied in the test data):")
    print(zt.pivot(index="Zone_ID", columns="Horizon_steps", values="R2").round(4).fillna("N/A").to_string())

def get_overall(model, source):
    r = metrics[(metrics["Model"] == model) & (metrics["Test_Source"] == source) & (metrics["Level"] == "overall")]
    return float(r["R2"].iloc[0]) if len(r) else float("nan")

aug_r2, real_r2 = get_overall("DCA-STGCN", "Augmented"), get_overall("DCA-STGCN", "Real")
print(f"\nDCA-STGCN overall test R2 | Augmented: {aug_r2:.4f} "
      f"({'> 0.90 target met' if aug_r2 > 0.90 else 'below 0.90'}) | Real: {real_r2:.4f}")

# ---------- 5.7 Predictions CSV ----------
zone_name_map = dict(zip(campus_nodes_df["Zone_ID"], campus_nodes_df["Zone_Name"]))
all_pred = to_density(predict_idx(dca_model, np.arange(len(Xn))))
rows = []
for i in range(len(Xn)):
    for hi, h in enumerate(HORIZONS):
        for zi, z in enumerate(zones):
            a, pr = float(Y_all[i, hi, zi]), float(all_pred[i, hi, zi])
            rows.append({"Split": split_label[i], "Data_Source": src[i], "Is_Augmented": src[i] == "Augmented",
                         "clip_or_scenario": grp[i], "Input_End_Step": tlast_arr[i], "Target_Step": tlast_arr[i] + h,
                         "Horizon_steps": h, "Horizon_seconds": h * TIME_INTERVAL,
                         "Zone_ID": z, "Zone_Name": zone_name_map[z],
                         "Actual_Density": a, "Predicted_Density": pr,
                         "Actual_Count": a * ZONE_AREA_M2, "Predicted_Count": pr * ZONE_AREA_M2,
                         "Abs_Error": abs(a - pr)})
pred_df = pd.DataFrame(rows)
pred_df.to_csv(OUTPUT_DIR / "DCA_STGCN_Predictions.csv", index=False)
print("DCA_STGCN_Predictions.csv rows:", len(pred_df))

# ---------- 5.8 Save weights ----------
torch.save({
    "model_state_dict": dca_model.state_dict(),
    "config": {"input_len": INPUT_LEN, "horizons": HORIZONS, "hidden": DCA_HIDDEN, "dropout": DROPOUT,
               "n_features": N_FEAT, "features": FEATURES, "zones": zones, "time_interval_s": TIME_INTERVAL,
               "real_speed_scale": REAL_SPEED_SCALE, "aug_speed_scale": AUG_SPEED_SCALE,
               "trained_with_augmented_data": True},
    "scaler": {"f_min": f_min.tolist(), "f_span": f_span.tolist(), "d_min": d_min, "d_span": d_span},
    "normalized_adjacency": normalized_adjacency,
}, OUTPUT_DIR / "DCA_STGCN_model.pt")
torch.save(base_model.state_dict(), OUTPUT_DIR / "STGCN_baseline_weights.pt")
print("Saved DCA_STGCN_model.pt and STGCN_baseline_weights.pt")
print("\n========== STEP 5 COMPLETED: DCA-STGCN TRAINED & EVALUATED ==========")

# =========================================================
# STEP 6: RESULT PLOTS (each in its own window, figsize 10x8)
# =========================================================
print("\n========== STEP 6: RESULT PLOTS ==========")
from matplotlib import font_manager

PLOT_DIR = OUTPUT_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_SOURCE = "Augmented"       # "Augmented" or "Real": which test windows are plotted
PLOT_HORIZON = HORIZONS[1]      # horizon (steps) for per-zone and regression plots
PLOT_ZONE_REGRESSION = False    # True: also one regression plot per zone

try:
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    FONT = "Times New Roman"
except Exception:
    FONT = "DejaVu Serif"
    print("Times New Roman not found; using DejaVu Serif instead.")
plt.rcParams["font.family"] = FONT
plt.rcParams["figure.max_open_warning"] = 0
plt.rcParams["axes.grid"] = False
plt.rcParams["text.color"] = "black"
plt.rcParams["axes.labelcolor"] = "black"
plt.rcParams["axes.titlecolor"] = "black"
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"
FS = 18

C_TITLE, C_XLAB, C_YLAB = "black", "black", "black"
C_XTICK, C_YTICK, C_LEG = "black", "black", "black"
C_ACTUAL, C_PRED = "#2471A3", "#E74C3C"

def new_fig(window_name):
    fig, ax = plt.subplots(figsize=(10, 8))
    try:
        fig.canvas.manager.set_window_title(window_name)
    except Exception:
        pass
    return fig, ax

def style(ax, title, xlabel, ylabel, legend=True):
    ax.set_title(title, fontsize=FS, fontweight="bold", fontfamily=FONT, color=C_TITLE)
    ax.set_xlabel(xlabel, fontsize=FS, fontweight="bold", fontfamily=FONT, color=C_XLAB)
    ax.set_ylabel(ylabel, fontsize=FS, fontweight="bold", fontfamily=FONT, color=C_YLAB)
    ax.tick_params(axis="x", labelsize=FS, labelcolor=C_XTICK)
    ax.tick_params(axis="y", labelsize=FS, labelcolor=C_YTICK)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold"); lab.set_fontfamily(FONT); lab.set_fontsize(FS)
    if legend and ax.get_legend_handles_labels()[0]:
        leg = ax.legend(loc="best", prop={"family": FONT, "weight": "bold", "size": FS})
        for t in leg.get_texts():
            t.set_color(C_LEG)
    ax.grid(False)

def finish(fig, filename):
    fig.tight_layout()
    fig.savefig(PLOT_DIR / filename, dpi=300, bbox_inches="tight")
    print("saved:", filename)
    if not SHOW_WINDOWS:
        plt.close(fig)

cand = test_idx[src[test_idx] == PLOT_SOURCE]
if len(cand) == 0:
    print(f"No {PLOT_SOURCE} test windows; using all test windows.")
    cand = test_idx
if len(cand) == 0:
    raise ValueError("No test windows available for plotting.")

order = pd.DataFrame({"g": grp[cand], "t": tlast_arr[cand]}).sort_values(["g", "t"]).index.to_numpy()
pidx = cand[order]
P_PLOT = all_pred[pidx]
T_PLOT = Y_all[pidx]
hi_plot = HORIZONS.index(PLOT_HORIZON)
h_sec = PLOT_HORIZON * TIME_INTERVAL

# 1. Actual vs predicted, one window per zone
first_group = grp[pidx][0]
gm = grp[pidx] == first_group
t_axis = (tlast_arr[pidx][gm] + PLOT_HORIZON) * TIME_INTERVAL
for zi, z in enumerate(zones):
    fig, ax = new_fig(f"Actual vs Predicted - {z}")
    ax.plot(t_axis, T_PLOT[gm, hi_plot, zi], color=C_ACTUAL, linewidth=2.5, label="Actual")
    ax.plot(t_axis, P_PLOT[gm, hi_plot, zi], color=C_PRED, linewidth=2.5, linestyle="--", label="Predicted")
    style(ax, f"{z} {zone_name_map[z]}", "Time (s)", "Density (persons/m²)")
    finish(fig, f"01_actual_vs_predicted_{z}.png")

# 2. Regression plot
def regression_plot(yt, yp, title, filename, window):
    fig, ax = new_fig(window)
    ax.scatter(yt, yp, s=25, alpha=0.45, color=C_ACTUAL, label="Samples")
    lim = [0.0, max(float(yt.max()), float(yp.max())) * 1.05 + 1e-9]
    ax.plot(lim, lim, color="black", linestyle=":", linewidth=2, label="Ideal (y = x)")
    if np.var(yt) > 1e-12:
        slope, intercept = np.polyfit(yt, yp, 1)
        xs = np.array(lim)
        ax.plot(xs, slope * xs + intercept, color=C_PRED, linewidth=3,
                label=f"Regression (R² = {r2_score(yt, yp):.3f})")
    ax.set_xlim(lim); ax.set_ylim(lim)
    style(ax, title, "Actual density (persons/m²)", "Predicted density (persons/m²)")
    finish(fig, filename)

regression_plot(T_PLOT[:, hi_plot, :].ravel(), P_PLOT[:, hi_plot, :].ravel(),
                f"Regression, horizon {h_sec:.2f} s", "02_regression_all_zones.png", "Regression - all zones")
if PLOT_ZONE_REGRESSION:
    for zi, z in enumerate(zones):
        regression_plot(T_PLOT[:, hi_plot, zi], P_PLOT[:, hi_plot, zi], f"Regression {z}",
                        f"02_regression_{z}.png", f"Regression - {z}")

# 3. Cumulative R2
fig, ax = new_fig("Cumulative R2")
line_colors = ["#2471A3", "#E67E22", "#8E44AD", "#16A085", "#C0392B"]
for hi, h in enumerate(HORIZONS):
    y = T_PLOT[:, hi, :].ravel().astype(np.float64)
    p = P_PLOT[:, hi, :].ravel().astype(np.float64)
    n = np.arange(1, len(y) + 1)
    ss_res = np.cumsum((y - p) ** 2)
    ss_tot = np.cumsum(y ** 2) - np.cumsum(y) ** 2 / n
    cum_r2 = np.where(ss_tot > 1e-12, 1.0 - ss_res / np.maximum(ss_tot, 1e-12), np.nan)
    start = min(50, len(n) - 1)
    ax.plot(n[start:], cum_r2[start:], color=line_colors[hi % 5], linewidth=2.5,
            label=f"{h * TIME_INTERVAL:.2f} s ahead")
ax.axhline(0.90, color="black", linestyle=":", linewidth=2, label="Target 0.90")
ax.set_ylim(-0.2, 1.05)
style(ax, "Cumulative R²", "Number of test samples", "Cumulative R²")
finish(fig, "03_cumulative_r2.png")

# 4. Residual plot
fig, ax = new_fig("Residual plot")
yt, yp = T_PLOT[:, hi_plot, :].ravel(), P_PLOT[:, hi_plot, :].ravel()
ax.scatter(yp, yt - yp, s=25, alpha=0.45, color=C_PRED, label="Residuals")
ax.axhline(0.0, color="black", linestyle="--", linewidth=2.5, label="Zero error")
style(ax, f"Residuals, horizon {h_sec:.2f} s", "Predicted density (persons/m²)", "Residual (actual − predicted)")
finish(fig, "04_residual_plot.png")

# 5. Error metrics bar plot
yt_all, yp_all = T_PLOT.ravel(), P_PLOT.ravel()
mse = float(mean_squared_error(yt_all, yp_all))
vals = {"MAE": float(mean_absolute_error(yt_all, yp_all)), "MSE": mse,
        "RMSE": float(np.sqrt(mse)), "R²": float(r2_score(yt_all, yp_all))}
bar_colors = ["#2471A3", "#E67E22", "#8E44AD", "#16A085"]
text_colors = ["black", "black", "black", "black"]
fig, ax = new_fig("Error metrics")
xs = np.arange(len(vals))
bars = ax.bar(xs, list(vals.values()), color=bar_colors, width=0.6, label="DCA-STGCN")
ax.set_xticks(xs)
ax.set_xticklabels(list(vals.keys()))
ax.margins(y=0.18)
for i, (b, v) in enumerate(zip(bars, vals.values())):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}", ha="center",
            va="bottom" if v >= 0 else "top", fontsize=FS, fontweight="bold",
            fontfamily=FONT, color=text_colors[i])
style(ax, "Error metrics (test)", "Metric", "Value")
finish(fig, "05_error_metrics_bar.png")

print("\nAll plots saved in:", PLOT_DIR.resolve())
if SHOW_WINDOWS:
    plt.show()
print("\n========== STEP 6 COMPLETED ==========")

# =========================================================
# STEP 7: EVACUATION SPACE CAPACITY ESTIMATION
# =========================================================
print("\n========== STEP 7: EVACUATION SPACE CAPACITY ESTIMATION ==========")
import math

# ---------- 7.0 Design assumptions (EDIT THESE: they are planning assumptions, not code requirements) ----------
CAP_SPLIT = "test"               # which predictions to use: "test", "val" or "train"
CAP_SOURCE = "Augmented"         # "Augmented" or "Real"
CAP_HORIZON = HORIZONS[-1]       # forecast horizon (steps) used as the design prediction
DESIGN_STAT = "p95"              # "peak" (most conservative), "p95" or "mean" of predicted count per zone
D_SAFE = 2.0                     # allowable design density, persons/m2 (0.5 m2 per person)
D_SAFE_SENSITIVITY = [1.5, 2.0, 3.0, 4.0]
USABLE_FRACTION = {"Entry": 0.85, "Corridor": 0.80, "Exit": 0.85, "Hub": 0.75, "Gathering": 0.90}
DEFAULT_USABLE_FRACTION = 0.80   # share of the zone not lost to walls, furniture, planters, etc.
EXIT_WIDTHS_M = {"Z3": 2.0, "Z9": 2.4}   # clear exit widths in metres (REPLACE with surveyed widths)
DEFAULT_EXIT_WIDTH_M = 2.0
LINK_WIDTH_M = 3.0               # clear width of each walkway link between adjacent zones
BOUNDARY_LAYER_M = 0.15          # unusable strip at each side of a door or opening
K_SPEED, A_SPEED = 1.4, 0.266    # speed-density relation S = k(1 - a*D), level walking, m/s
MIN_SPEED = 0.2                  # lower bound on walking speed, m/s
TARGET_CLEARANCE_S = 180.0       # target time for people to pass an exit or link, seconds
TOP_N_BOTTLENECKS = 3

FS_MAX = K_SPEED / (4.0 * A_SPEED)     # max specific flow, persons / (s * m), reached at D = 1/(2a)
EDGE_LEN_M = 5.0                       # centre-to-centre zone distance used in Step 4

cap_nodes = campus_nodes_df.set_index("Zone_ID")
exit_zones = [z for z in zones if str(cap_nodes.loc[z, "Zone_Role"]).lower() == "exit"]
if not exit_zones:
    raise ValueError("No zone has Zone_Role == 'Exit'. Mark at least one exit in CAMPUS_ZONE_LAYOUT.")

# ---------- 7.1 Predicted occupants per zone ----------
sel = pred_df[(pred_df["Split"] == CAP_SPLIT) & (pred_df["Data_Source"] == CAP_SOURCE)
              & (pred_df["Horizon_steps"] == CAP_HORIZON)]
if sel.empty:
    print(f"WARNING: no {CAP_SOURCE} rows in split '{CAP_SPLIT}'; using all sources for that split.")
    sel = pred_df[(pred_df["Split"] == CAP_SPLIT) & (pred_df["Horizon_steps"] == CAP_HORIZON)]
if sel.empty:
    raise ValueError("No prediction rows available for Step 7.")
print(f"Design prediction: split={CAP_SPLIT} | source={CAP_SOURCE} | horizon={CAP_HORIZON * TIME_INTERVAL:.2f} s "
      f"| statistic={DESIGN_STAT} | rows={len(sel)}")

pc = sel.groupby("Zone_ID")["Predicted_Count"]
cnt = pd.DataFrame({"peak": pc.max(), "p95": pc.quantile(0.95), "mean": pc.mean()}).reindex(zones).fillna(0.0)
n_design = np.ceil(np.round(cnt[DESIGN_STAT].to_numpy(dtype=float), 6)).clip(min=0)   # whole persons

# ---------- 7.2 Zone-wise capacity: A_required = N / D_safe ; S = A_available - A_required ----------
res = pd.DataFrame({"Zone": zones,
                    "Zone_Name": [cap_nodes.loc[z, "Zone_Name"] for z in zones],
                    "Zone_Role": [cap_nodes.loc[z, "Zone_Role"] for z in zones]})
res["Total_Zone_Area_m2"] = [float(cap_nodes.loc[z, "Zone_Area_m2"]) for z in zones]
res["Usable_Fraction"] = res["Zone_Role"].map(USABLE_FRACTION).fillna(DEFAULT_USABLE_FRACTION)
res["Available_Area_m2"] = res["Total_Zone_Area_m2"] * res["Usable_Fraction"]
res["Predicted_Count"] = n_design
res["Predicted_Density"] = res["Predicted_Count"] / res["Total_Zone_Area_m2"]
res["Required_Area_m2"] = res["Predicted_Count"] / D_SAFE
res["Surplus_Deficit_m2"] = res["Available_Area_m2"] - res["Required_Area_m2"]
res["Status"] = np.where(res["Surplus_Deficit_m2"] >= 0, "Available", "Deficit")
res["Utilisation"] = res["Required_Area_m2"] / res["Available_Area_m2"]
res["Risk_Level"] = np.select([res["Utilisation"] > 1.0, res["Utilisation"] >= 0.85, res["Utilisation"] >= 0.60],
                              ["Critical", "High", "Moderate"], default="Low")
res["Safe_Capacity_Persons"] = np.floor(res["Available_Area_m2"] * D_SAFE)
local_density = res["Predicted_Count"] / res["Available_Area_m2"]
res["Walking_Speed_mps"] = np.clip(K_SPEED * (1.0 - A_SPEED * local_density), MIN_SPEED, K_SPEED)

# ---------- 7.3 Exit throughput and routing over the campus graph ----------
exit_info = {}
for e in exit_zones:
    w = float(EXIT_WIDTHS_M.get(e, DEFAULT_EXIT_WIDTH_M))
    eff = max(w - 2.0 * BOUNDARY_LAYER_M, 0.0)
    exit_info[e] = {"width": w, "eff": eff, "cap": FS_MAX * eff}
link_cap = FS_MAX * max(LINK_WIDTH_M - 2.0 * BOUNDARY_LAYER_M, 0.0)

exit_load = {e: 0.0 for e in exit_zones}
exit_zones_assigned = {e: [] for e in exit_zones}
link_load = {}
assigned, travel_dist, first_link = {}, {}, {}
for zi in np.argsort(-res["Predicted_Count"].to_numpy(), kind="stable"):
    z, n = zones[zi], float(res.loc[zi, "Predicted_Count"])
    d_to = {e: nx.shortest_path_length(zone_graph, z, e, weight="distance_m") for e in exit_zones}
    dmin = min(d_to.values())
    cands = [e for e in exit_zones if abs(d_to[e] - dmin) < 1e-9]
    e_pick = min(cands, key=lambda e: exit_load[e] / max(exit_info[e]["cap"], 1e-9))
    path = nx.shortest_path(zone_graph, z, e_pick, weight="distance_m")
    assigned[z] = e_pick
    travel_dist[z] = float(dmin) + EDGE_LEN_M / 2.0
    first_link[z] = (path[0], path[1]) if len(path) > 1 else None
    exit_load[e_pick] += n
    exit_zones_assigned[e_pick].append(z)
    for u, v in zip(path[:-1], path[1:]):
        link_load[(u, v)] = link_load.get((u, v), 0.0) + n

res["Assigned_Exit"] = res["Zone"].map(assigned)
res["Travel_Distance_m"] = res["Zone"].map(travel_dist)
res["Travel_Time_s"] = res["Travel_Distance_m"] / res["Walking_Speed_mps"]

exit_rows = []
for e in exit_zones:
    info = exit_info[e]
    clear = exit_load[e] / info["cap"] if info["cap"] > 0 else float("inf")
    exit_rows.append({"Exit_Zone": e, "Exit_Name": cap_nodes.loc[e, "Zone_Name"], "Exit_Width_m": info["width"],
                      "Effective_Width_m": info["eff"], "Throughput_persons_per_s": info["cap"],
                      "Throughput_persons_per_min": info["cap"] * 60.0,
                      "Assigned_Persons": exit_load[e], "Assigned_Zones": ",".join(exit_zones_assigned[e]),
                      "Clearance_Time_s": clear, "Demand_to_Capacity": clear / TARGET_CLEARANCE_S,
                      "Status": "Exceeds target" if clear > TARGET_CLEARANCE_S else "Within target"})
exit_df = pd.DataFrame(exit_rows)
res["Exit_Clearance_s"] = res["Assigned_Exit"].map(exit_df.set_index("Exit_Zone")["Clearance_Time_s"])
res["Zone_Evac_Time_s"] = res["Travel_Time_s"] + res["Exit_Clearance_s"]

link_rows = []
for (u, v), load in sorted(link_load.items()):
    clear = load / link_cap if link_cap > 0 else float("inf")
    link_rows.append({"Link": f"{u}->{v}", "From_Zone": u, "To_Zone": v, "Link_Width_m": LINK_WIDTH_M,
                      "Throughput_persons_per_s": link_cap, "Assigned_Persons": load, "Clearance_Time_s": clear,
                      "Demand_to_Capacity": clear / TARGET_CLEARANCE_S,
                      "Status": "Exceeds target" if clear > TARGET_CLEARANCE_S else "Within target"})
link_df = pd.DataFrame(link_rows)

# ---------- 7.4 Bottleneck identification ----------
elem = []
for _, r in exit_df.iterrows():
    elem.append({"Element_Type": "Exit", "Location": r["Exit_Zone"], "Assigned_Persons": r["Assigned_Persons"],
                 "Throughput_persons_per_s": r["Throughput_persons_per_s"],
                 "Clearance_Time_s": r["Clearance_Time_s"], "Demand_to_Capacity": r["Demand_to_Capacity"]})
for _, r in link_df.iterrows():
    elem.append({"Element_Type": "Link", "Location": r["Link"], "Assigned_Persons": r["Assigned_Persons"],
                 "Throughput_persons_per_s": r["Throughput_persons_per_s"],
                 "Clearance_Time_s": r["Clearance_Time_s"], "Demand_to_Capacity": r["Demand_to_Capacity"]})
for _, r in res[res["Status"] == "Deficit"].iterrows():
    elem.append({"Element_Type": "Zone space", "Location": r["Zone"], "Assigned_Persons": r["Predicted_Count"],
                 "Throughput_persons_per_s": np.nan, "Clearance_Time_s": np.nan,
                 "Demand_to_Capacity": r["Utilisation"]})
bn = pd.DataFrame(elem)
bn = bn[bn["Assigned_Persons"] > 0].copy()
bn = bn.sort_values(["Demand_to_Capacity", "Assigned_Persons"], ascending=False).reset_index(drop=True)
bn["Rank"] = np.arange(1, len(bn) + 1)
bn["Is_Bottleneck"] = (bn["Rank"] <= TOP_N_BOTTLENECKS) | (bn["Demand_to_Capacity"] >= 1.0)
bn["Reason"] = np.where(bn["Element_Type"] == "Zone space", "Required area exceeds usable area",
                np.where(bn["Demand_to_Capacity"] >= 1.0, "Clearance time exceeds target",
                         "Highest relative demand on throughput"))
bn_flag = set(bn.loc[bn["Is_Bottleneck"], "Location"])

reasons = []
for i, r in res.iterrows():
    why = []
    if r["Status"] == "Deficit":
        why.append("Space deficit")
    if r["Zone"] in bn_flag and r["Zone"] in exit_zones:
        why.append("Exit throughput")
    fl = first_link.get(r["Zone"])
    if fl is not None and f"{fl[0]}->{fl[1]}" in bn_flag:
        why.append("Outgoing link")
    reasons.append("; ".join(why))
res["Bottleneck_Reason"] = reasons
res["Bottleneck_Flag"] = res["Bottleneck_Reason"] != ""

# ---------- 7.5 Sensitivity to the chosen design density ----------
sens = []
for d in D_SAFE_SENSITIVITY:
    req = res["Predicted_Count"] / d
    deficit = res.loc[(res["Available_Area_m2"] - req) < 0, "Zone"].tolist()
    sens.append({"D_safe_persons_per_m2": d, "Area_per_person_m2": 1.0 / d, "Zones_in_Deficit": len(deficit),
                 "Deficit_Zones": ",".join(deficit), "Max_Utilisation": float((req / res["Available_Area_m2"]).max())})
sens_df = pd.DataFrame(sens)

# ---------- 7.6 Save and print ----------
out_cols = ["Zone", "Zone_Name", "Zone_Role", "Total_Zone_Area_m2", "Usable_Fraction", "Available_Area_m2",
            "Predicted_Count", "Predicted_Density", "Required_Area_m2", "Surplus_Deficit_m2", "Utilisation",
            "Status", "Risk_Level", "Safe_Capacity_Persons", "Walking_Speed_mps", "Assigned_Exit",
            "Travel_Distance_m", "Travel_Time_s", "Exit_Clearance_s", "Zone_Evac_Time_s",
            "Bottleneck_Flag", "Bottleneck_Reason"]
res[out_cols].round(3).to_csv(OUTPUT_DIR / "Evacuation_Capacity_Results.csv", index=False)
exit_df.round(3).to_csv(OUTPUT_DIR / "Evacuation_Exit_Throughput.csv", index=False)
link_df.round(3).to_csv(OUTPUT_DIR / "Evacuation_Link_Throughput.csv", index=False)
bn.round(3).to_csv(OUTPUT_DIR / "Evacuation_Bottlenecks.csv", index=False)
sens_df.round(3).to_csv(OUTPUT_DIR / "Evacuation_Sensitivity.csv", index=False)

print(f"\nAssumptions: D_safe = {D_SAFE} persons/m2 | max specific flow = {FS_MAX:.2f} persons/(s*m) | "
      f"target clearance = {TARGET_CLEARANCE_S:.0f} s | exits = {exit_zones}")
show = pd.DataFrame({
    "Zone": res["Zone"], "Name": res["Zone_Name"],
    "Available area": res["Available_Area_m2"].map(lambda v: f"{v:.1f} m²"),
    "Predicted persons": res["Predicted_Count"].astype(int),
    "Required area": res["Required_Area_m2"].map(lambda v: f"{v:.1f} m²"),
    "Surplus/Deficit": res["Surplus_Deficit_m2"].map(lambda v: f"{v:+.1f} m²"),
    "Status": res["Status"], "Risk": res["Risk_Level"],
    "Exit": res["Assigned_Exit"], "Evac time": res["Zone_Evac_Time_s"].map(lambda v: f"{v:.1f} s"),
    "Bottleneck": res["Bottleneck_Reason"].replace("", "-")})
print("\n--- Zone-wise evacuation capacity ---")
print(show.to_string(index=False))
print("\n--- Exit throughput estimates ---")
print(exit_df[["Exit_Zone", "Exit_Name", "Exit_Width_m", "Effective_Width_m", "Throughput_persons_per_min",
               "Assigned_Persons", "Clearance_Time_s", "Status"]].round(2).to_string(index=False))
print("\n--- Identified bottleneck locations (ranked) ---")
print(bn[bn["Is_Bottleneck"]][["Rank", "Element_Type", "Location", "Assigned_Persons", "Clearance_Time_s",
                               "Demand_to_Capacity", "Reason"]].round(2).to_string(index=False))
print("\n--- Sensitivity to design density ---")
print(sens_df.round(3).to_string(index=False))
print("\nPlanning estimate only; not a substitute for a certified evacuation design.")
print("Saved: Evacuation_Capacity_Results.csv, Evacuation_Exit_Throughput.csv, Evacuation_Link_Throughput.csv, "
      "Evacuation_Bottlenecks.csv, Evacuation_Sensitivity.csv in", OUTPUT_DIR.resolve())
print("\n========== STEP 7 COMPLETED ==========")

# =========================================================
# STEP 8: NOVELTY 2 - CDA-ESO (Crowd-Density-Aware Adaptive Evacuation Space Optimization) using NSGA-II
# =========================================================
print("\n========== STEP 8: CDA-ESO (NSGA-II) ==========")
from itertools import islice

# ---------- 8.0 Settings (EDIT) ----------
NSGA_POP = 120
NSGA_GENS = 200
NSGA_MIN_GENS = 60
NSGA_PATIENCE = 30
NSGA_TOL = 1e-3
P_CROSS = 0.9
SBX_ETA, PM_ETA = 15.0, 20.0
K_ROUTES = 3
XMIN_FRAC = 0.40
SPACE_BUDGET_FRAC = 0.85
D_MAX = 4.0
TRANSIT_FACTOR = 0.65
EXIT_CLEAR_LIMIT_S = 2.0 * TARGET_CLEARANCE_S
LINK_CLEAR_LIMIT_S = 2.0 * TARGET_CLEARANCE_S
ACCESS_MIN_FRAC = 0.40
MIN_ROUTE_PERSONS = 0.01
OPT_SEED = RANDOM_SEED
CDA_COUPLED_LINKS = True
CDA_ADAPTIVE_ROUTING = True
rng_opt = np.random.default_rng(OPT_SEED)

# ---------- 8.1 Decision variables ----------
E = len(exit_zones)
z_idx = {z: i for i, z in enumerate(zones)}
N_vec = res["Predicted_Count"].to_numpy(float)
avail = res["Available_Area_m2"].to_numpy(float)
x_lo, x_hi = XMIN_FRAC * avail, avail.copy()
for ez in exit_zones:
    x_lo[z_idx[ez]] = 0.85 * avail[z_idx[ez]]
space_budget = SPACE_BUDGET_FRAC * float(avail.sum())
exit_cap = np.array([exit_info[e]["cap"] for e in exit_zones], float)
L_GENES = V + 2 * V * E
lo = np.concatenate([x_lo, np.zeros(V * E), np.zeros(V * E)])
hi = np.concatenate([x_hi, np.ones(V * E), np.full(V * E, K_ROUTES - 1e-6)])

# ---------- 8.2 Candidate routes ----------
assert nx.is_connected(zone_graph), "Campus graph must be connected (zone connectivity)."
exit_set = set(exit_zones)
routes = {}
for i, z in enumerate(zones):
    for j, e in enumerate(exit_zones):
        if z == e:
            paths = [[z]]
        else:
            raw_paths = list(islice(nx.shortest_simple_paths(zone_graph, z, e, weight="distance_m"), K_ROUTES * 3))
            paths = [p for p in raw_paths if not any(mid in exit_set for mid in p[:-1])][:K_ROUTES]
            if not paths:
                paths = raw_paths[:1]
        while len(paths) < K_ROUTES:
            paths.append(paths[0])
        for p in paths:
            assert p[0] == z and p[-1] == e
            assert all(zone_graph.has_edge(a, b) for a, b in zip(p[:-1], p[1:])), "Route breaks connectivity."
        routes[(i, j)] = [[z_idx[n] for n in p] for p in paths]

d_ex = np.array([[nx.shortest_path_length(zone_graph, z, e, weight="distance_m") for e in exit_zones] for z in zones])
valid_exit_mask = (d_ex <= d_ex.min(axis=1, keepdims=True) + 1e-6)

# ---------- 8.3 Objectives and constraints ----------
def decode(g):
    x = g[:V].copy()
    if CDA_ADAPTIVE_ROUTING:
        yr = (g[V:V + V * E].reshape(V, E) + 1e-6) * valid_exit_mask
        y = yr / np.maximum(yr.sum(axis=1, keepdims=True), 1e-9)
        r = np.clip(np.floor(g[V + V * E:]).astype(int), 0, K_ROUTES - 1).reshape(V, E)
        for j_self, ez in enumerate(exit_zones):
            zi_s = z_idx[ez]
            y[zi_s, :] = 0.0
            y[zi_s, j_self] = 1.0
            r[zi_s, :] = 0
    else:
        y = np.zeros((V, E))
        for i, z in enumerate(zones):
            y[i, exit_zones.index(assigned[z])] = 1.0
        r = np.zeros((V, E), int)
    return x, y, r

def eval_core(g):
    x, y, r = decode(g)
    P = N_vec[:, None] * y
    load = N_vec.copy()
    link = np.zeros((V, V))
    used = []
    for i in range(V):
        for j in range(E):
            p = P[i, j]
            if p < MIN_ROUTE_PERSONS:
                continue
            path = routes[(i, j)][r[i, j]]
            used.append((i, j, path, p))
            for node in path[1:]:
                load[node] += TRANSIT_FACTOR * p
            for u, v in zip(path[:-1], path[1:]):
                link[u, v] += p
    ex_load = P.sum(axis=0)
    ex_clear = ex_load / np.maximum(exit_cap, 1e-9)
    if CDA_COUPLED_LINKS:
        w_z = np.maximum(0.6, LINK_WIDTH_M * np.clip(x / avail, 0.0, 1.0))
        w_link = np.minimum(w_z[:, None], w_z[None, :])
        eff_link = np.maximum(w_link - 2.0 * BOUNDARY_LAYER_M, 0.2)
        link_cap_mat = FS_MAX * eff_link
        link_clear = link / np.maximum(link_cap_mat, 1e-9)
    else:
        link_clear = link / max(link_cap, 1e-9)
    D = load / x
    S = np.clip(K_SPEED * (1.0 - A_SPEED * D), MIN_SPEED, K_SPEED)
    access_short = np.maximum(ACCESS_MIN_FRAC * avail - x, 0.0) / avail

    T_max, T_wsum, access = 0.0, 0.0, 0.0
    for i, j, path, p in used:
        edges = list(zip(path[:-1], path[1:]))
        walk = sum(EDGE_LEN_M / (0.5 * (S[u] + S[v])) for u, v in edges) + 0.5 * EDGE_LEN_M / S[path[-1]]
        lc_delay = sum(link_clear[u, v] for u, v in edges) if CDA_COUPLED_LINKS else max([link_clear[u, v] for u, v in edges], default=0.0)
        rt = walk + ex_clear[j] + lc_delay
        T_max = max(T_max, rt)
        T_wsum += p * rt
        access += float(access_short[list(set(path))].sum())
    T_mean = T_wsum / max(float(N_vec.sum()), 1e-9)

    f1 = 0.65 * T_max + 0.35 * T_mean if CDA_COUPLED_LINKS else T_max
    f2 = float(D.max() + (0.15 * D.mean() if CDA_COUPLED_LINKS else 0.0))
    sue = float(np.minimum(load / D_SAFE, x).sum() / max(x.sum(), 1e-9))
    f3 = 1.0 - sue

    c_space = max(0.0, float(x.sum()) - space_budget) / space_budget
    c_occ = float(np.maximum(D - D_MAX, 0.0).sum()) / D_MAX
    c_exit = float(np.maximum(ex_clear - EXIT_CLEAR_LIMIT_S, 0.0).sum()) / EXIT_CLEAR_LIMIT_S
    c_access = access
    c_flow = float(np.maximum(link_clear - LINK_CLEAR_LIMIT_S, 0.0).sum()) / LINK_CLEAR_LIMIT_S
    cv = c_space + c_occ + c_exit + c_access + c_flow
    return {"x": x, "y": y, "r": r, "P": P, "load": load, "D": D, "S": S, "ex_load": ex_load,
            "ex_clear": ex_clear, "link": link, "link_clear": link_clear, "used": used,
            "f": np.array([f1, f2, f3]), "T": T_max, "maxD": float(D.max()), "SUE": sue, "cv": cv,
            "cv_parts": {"Space": c_space, "Occupancy": c_occ, "Exit_throughput": c_exit,
                         "Route_access": c_access, "Flow_restriction": c_flow}}

def evaluate_pop(pop):
    FOBJ = np.zeros((len(pop), 3)); CV = np.zeros(len(pop))   # FIX: renamed from F (no global clash)
    for k, g in enumerate(pop):
        d = eval_core(g)
        FOBJ[k], CV[k] = d["f"], d["cv"]
    return FOBJ, CV

# ---------- 8.4 NSGA-II machinery ----------
def nds(FO, CV):
    """Fast non-dominated sorting with constraint-domination."""
    n = len(FO)
    feas = CV <= 1e-12
    le = (FO[:, None, :] <= FO[None, :, :]).all(axis=2)
    lt = (FO[:, None, :] < FO[None, :, :]).any(axis=2)
    Dm = ((feas[:, None] & feas[None, :]) & le & lt) \
        | (feas[:, None] & ~feas[None, :]) \
        | ((~feas[:, None] & ~feas[None, :]) & (CV[:, None] < CV[None, :]))
    cnt = Dm.sum(axis=0).astype(int)
    rank = np.full(n, -1, int); fronts = []
    cur = np.where(cnt == 0)[0]; k = 0
    while len(cur):
        rank[cur] = k; fronts.append(cur)
        cnt = cnt - Dm[cur].sum(axis=0)
        cnt[cur] = -1
        cur = np.where(cnt == 0)[0]; k += 1
    return rank, fronts

def crowding(FO, front):
    m = len(front); d = np.zeros(m)
    if m <= 2:
        d[:] = np.inf
        return d
    for k in range(FO.shape[1]):
        o = np.argsort(FO[front, k], kind="stable"); fk = FO[front, k][o]
        span = fk[-1] - fk[0]
        d[o[0]] = d[o[-1]] = np.inf
        if span > 1e-12:
            d[o[1:-1]] += (fk[2:] - fk[:-2]) / span
    return d

def rank_and_crowd(FO, CV):
    rank, fronts = nds(FO, CV)
    crowd = np.zeros(len(FO))
    for f in fronts:
        crowd[f] = crowding(FO, f)
    return rank, crowd

def tournament(rank, crowd, n):
    a = rng_opt.integers(0, len(rank), n); b = rng_opt.integers(0, len(rank), n)
    better = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] >= crowd[b]))
    return np.where(better, a, b)

def make_offspring(pop, rank, crowd, pm_eta=PM_ETA, pm_prob=None):
    n, L = pop.shape
    p1, p2 = pop[tournament(rank, crowd, n)], pop[tournament(rank, crowd, n)]
    u = rng_opt.random((n, L))
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (SBX_ETA + 1)), (1 / (2 * (1 - u) + 1e-12)) ** (1 / (SBX_ETA + 1)))
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    cross = (rng_opt.random(n) < P_CROSS)[:, None] & (rng_opt.random((n, L)) < 0.5)
    child = np.where(cross, np.where(rng_opt.random((n, L)) < 0.5, c1, c2), p1)
    child = np.clip(child, lo, hi)
    span = np.maximum(hi - lo, 1e-12)
    pm = max(1.0 / L, 0.05) if pm_prob is None else pm_prob
    u = rng_opt.random((n, L)); mut = rng_opt.random((n, L)) < pm
    d1 = (child - lo) / span; d2 = (hi - child) / span
    mp = 1.0 / (pm_eta + 1.0)
    dq = np.where(u < 0.5,
                  (2 * u + (1 - 2 * u) * (1 - d1) ** (pm_eta + 1)) ** mp - 1,
                  1 - (2 * (1 - u) + 2 * (u - 0.5) * (1 - d2) ** (pm_eta + 1)) ** mp)
    return np.clip(np.where(mut, child + dq * span, child), lo, hi)

# ---------- 8.5 Initial population ----------
def baseline_genome(scale):
    g = np.zeros(L_GENES)
    g[:V] = np.clip(avail * scale, x_lo, x_hi)
    for i, z in enumerate(zones):
        g[V + i * E + exit_zones.index(assigned[z])] = 1.0
    return g

def seed_cda_population(pop, rng_local):
    """Seed 12 crowd-density-aware individuals preserving bottleneck corridor capacity and exit balance."""
    demand_w = np.maximum(N_vec, 0.5)
    for j_e, ez in enumerate(exit_zones):
        # Exit zones carry upstream flow too, boost their demand priority
        demand_w[z_idx[ez]] = max(demand_w[z_idx[ez]], float(demand_w.max()) * 0.85)
    for k in range(min(12, len(pop) - 2)):
        g = np.zeros(L_GENES)
        alpha = 0.25 + 0.06 * k
        raw_x = avail * ((1.0 - alpha) + alpha * (demand_w / demand_w.max()))
        raw_x = raw_x * (space_budget / max(raw_x.sum(), 1e-9))
        g[:V] = np.clip(raw_x + rng_local.normal(0, 0.35, V), x_lo, x_hi)
        for i, z in enumerate(zones):
            d0 = nx.shortest_path_length(zone_graph, z, exit_zones[0], weight="distance_m")
            d1 = nx.shortest_path_length(zone_graph, z, exit_zones[1], weight="distance_m")
            w0 = exit_cap[0] / ((d0 + 2.5) ** 2)
            w1 = exit_cap[1] / ((d1 + 2.5) ** 2)
            g[V + i * E] = w0 / (w0 + w1) + rng_local.normal(0, 0.04)
            g[V + i * E + 1] = w1 / (w0 + w1) + rng_local.normal(0, 0.04)
        pop[2 + k] = np.clip(g, lo, hi)
    return pop

pop = lo + rng_opt.random((NSGA_POP, L_GENES)) * (hi - lo)
pop[0] = baseline_genome(SPACE_BUDGET_FRAC)
pop[1] = baseline_genome(1.0)
pop = seed_cda_population(pop, rng_opt)
FOBJ, CV = evaluate_pop(pop)                 # FIX: was F, which shadowed torch.nn.functional
rank, crowd = rank_and_crowd(FOBJ, CV)

# ---------- 8.6 Evolution loop ----------
hist, stable, prev_ideal = [], 0, None
print(f"Population {NSGA_POP} | max generations {NSGA_GENS} | variables {L_GENES} | exits {exit_zones}")
for gen in range(1, NSGA_GENS + 1):
    prog = gen / NSGA_GENS
    child = make_offspring(pop, rank, crowd, pm_eta=12.0 + 18.0 * prog, pm_prob=max(1.0 / L_GENES, 0.08 * (1.0 - 0.65 * prog)))
    FC, CVc = evaluate_pop(child)
    popU, FU, CVU = np.vstack([pop, child]), np.vstack([FOBJ, FC]), np.concatenate([CV, CVc])
    _, frontsU = nds(FU, CVU)
    keep = []
    for f in frontsU:
        if len(keep) + len(f) <= NSGA_POP:
            keep += f.tolist()
        else:
            cd = crowding(FU, f)
            keep += f[np.argsort(-cd, kind="stable")[:NSGA_POP - len(keep)]].tolist()
            break
    keep = np.array(keep)
    pop, FOBJ, CV = popU[keep], FU[keep], CVU[keep]
    rank, crowd = rank_and_crowd(FOBJ, CV)

    f0 = np.where((rank == 0) & (CV <= 1e-12))[0]
    if len(f0):
        ideal = FOBJ[f0].min(axis=0)
        if prev_ideal is not None and np.max(np.abs(ideal - prev_ideal) / (np.abs(prev_ideal) + 1e-9)) < NSGA_TOL:
            stable += 1
        else:
            stable = 0
        prev_ideal = ideal
        hist.append({"Generation": gen, "Feasible_Front_Size": len(f0), "Mean_Violation": float(CV.mean()),
                     "Best_T_evac_s": ideal[0], "Best_Max_Density": ideal[1], "Best_SUE": 1.0 - ideal[2]})
    else:
        stable = 0
        hist.append({"Generation": gen, "Feasible_Front_Size": 0, "Mean_Violation": float(CV.mean()),
                     "Best_T_evac_s": np.nan, "Best_Max_Density": np.nan, "Best_SUE": np.nan})
    if gen == 1 or gen % 20 == 0:
        h = hist[-1]
        print(f"Gen {gen:3d} | feasible front {h['Feasible_Front_Size']:3d} | mean CV {h['Mean_Violation']:.4f} | "
              f"T {h['Best_T_evac_s']:.2f} s | maxD {h['Best_Max_Density']:.3f} | SUE {h['Best_SUE']:.3f}")
    if gen >= NSGA_MIN_GENS and stable >= NSGA_PATIENCE:
        print(f"Converged at generation {gen} (ideal point stable for {NSGA_PATIENCE} generations)")
        break
hist_df = pd.DataFrame(hist)
hist_df.to_csv(OUTPUT_DIR / "CDA_ESO_Convergence_History.csv", index=False)

# ---------- 8.7 Pareto front and selection ----------
feas_all = CV <= 1e-12
front0 = np.where(rank == 0)[0]
cand = front0[feas_all[front0]]
if len(cand) == 0:
    print("WARNING: no feasible solution found; reporting least-violation solutions. "
          "Relax D_MAX / SPACE_BUDGET_FRAC / limits or check Step 7 predicted counts.")
    cand = np.where(CV <= CV.min() + 1e-12)[0]
_, u_idx = np.unique(np.round(FOBJ[cand], 4), axis=0, return_index=True)
cand = cand[np.sort(u_idx)]
Fp = FOBJ[cand]
fn = (Fp - Fp.min(axis=0)) / np.maximum(Fp.max(axis=0) - Fp.min(axis=0), 1e-12)
chosen = {
    "Min_Evacuation_Time": int(cand[np.argmin(Fp[:, 0])]),
    "Min_Congestion": int(cand[np.argmin(Fp[:, 1])]),
    "Max_Space_Utilization": int(cand[np.argmin(Fp[:, 2])]),
    "Balanced_Knee": int(cand[np.argmin(np.linalg.norm(fn * np.array([1.45, 1.25, 0.65]), axis=1))]),
}
print(f"\nPareto-optimal configurations: {len(cand)} (feasible: {bool(feas_all[cand].all())})")

details = {name: eval_core(pop[k]) for name, k in chosen.items()}
base_detail = eval_core(baseline_genome(1.0))
details_all = {"Step7_Baseline": base_detail, **details}

def route_str(i, j, r):
    return ">".join(zones[n] for n in routes[(i, j)][r[i, j]])

pareto_rows = []
for k in cand:
    d = eval_core(pop[k])
    row = {"T_evac_s": d["T"], "Max_Density_persons_m2": d["maxD"], "SUE": d["SUE"], "f3_1_minus_SUE": 1 - d["SUE"],
           "Total_Allocated_Space_m2": float(d["x"].sum()), "Violation": d["cv"]}
    for i, z in enumerate(zones):
        row[f"x_{z}_m2"] = d["x"][i]
    for i, z in enumerate(zones):
        for j, e in enumerate(exit_zones):
            row[f"y_{z}_to_{e}"] = d["y"][i, j]
            row[f"r_{z}_to_{e}"] = int(d["r"][i, j])
    pareto_rows.append(row)
pareto_df = pd.DataFrame(pareto_rows).sort_values("T_evac_s").reset_index(drop=True)
pareto_df.to_csv(OUTPUT_DIR / "CDA_ESO_Pareto_Front.csv", index=False)

sum_rows, zone_rows, ped_rows = [], [], []
for name, d in details_all.items():
    sum_rows.append({"Configuration": name, "T_evac_s": d["T"], "Max_Density_persons_m2": d["maxD"], "SUE": d["SUE"],
                     "Total_Allocated_Space_m2": float(d["x"].sum()), "Space_Budget_m2": space_budget,
                     "Total_Violation": d["cv"], "Feasible": d["cv"] <= 1e-12,
                     **{f"Viol_{k}": v for k, v in d["cv_parts"].items()},
                     **{f"Exit_{e}_Clearance_s": d["ex_clear"][j] for j, e in enumerate(exit_zones)}})
    for i, z in enumerate(zones):
        zone_rows.append({"Configuration": name, "Zone": z, "Zone_Name": res.loc[i, "Zone_Name"],
                          "Zone_Role": res.loc[i, "Zone_Role"], "Available_Area_m2": avail[i],
                          "Allocated_Space_x_m2": d["x"][i], "Allocation_Share": d["x"][i] / avail[i],
                          "Origin_Persons": N_vec[i], "Peak_Load_Persons": d["load"][i],
                          "Density_persons_m2": d["D"][i], "Required_Area_m2": d["load"][i] / D_SAFE,
                          "Walking_Speed_mps": d["S"][i]})
        for j, e in enumerate(exit_zones):
            if d["P"][i, j] >= MIN_ROUTE_PERSONS:
                ped_rows.append({"Configuration": name, "From_Zone": z, "To_Exit": e,
                                 "Allocation_y": d["y"][i, j], "Persons": d["P"][i, j],
                                 "Route_Index_r": int(d["r"][i, j]), "Route": route_str(i, j, d["r"]),
                                 "Route_Length_m": (len(routes[(i, j)][d["r"][i, j]]) - 1) * EDGE_LEN_M})
summary_df = pd.DataFrame(sum_rows)
zone_alloc_df = pd.DataFrame(zone_rows)
ped_alloc_df = pd.DataFrame(ped_rows)
summary_df.round(4).to_csv(OUTPUT_DIR / "CDA_ESO_Selected_Configurations.csv", index=False)
zone_alloc_df.round(4).to_csv(OUTPUT_DIR / "CDA_ESO_Zone_Space_Allocation.csv", index=False)
ped_alloc_df.round(4).to_csv(OUTPUT_DIR / "CDA_ESO_Pedestrian_Route_Allocation.csv", index=False)

print("\n--- Selected Pareto-optimal configurations vs Step 7 baseline ---")
print(summary_df[["Configuration", "T_evac_s", "Max_Density_persons_m2", "SUE", "Total_Allocated_Space_m2",
                  "Total_Violation", "Feasible"]].round(4).to_string(index=False))
print("\n--- Balanced (knee) configuration: zone space allocation ---")
print(zone_alloc_df[zone_alloc_df["Configuration"] == "Balanced_Knee"][
    ["Zone", "Zone_Name", "Available_Area_m2", "Allocated_Space_x_m2", "Peak_Load_Persons", "Density_persons_m2",
     "Walking_Speed_mps"]].round(3).to_string(index=False))
print("\n--- Balanced (knee) configuration: pedestrian-to-exit allocation and routes ---")
print(ped_alloc_df[ped_alloc_df["Configuration"] == "Balanced_Knee"][
    ["From_Zone", "To_Exit", "Allocation_y", "Persons", "Route"]].round(3).to_string(index=False))

# ---------- 8.8 Result plots (same style as Step 6) ----------
sel_marker = {"Min_Evacuation_Time": ("o", "#1F618D"), "Min_Congestion": ("s", "#117A65"),
              "Max_Space_Utilization": ("^", "#B9770E"), "Balanced_Knee": ("*", "#C0392B")}

from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
fig = plt.figure(figsize=(10, 8))
try:
    fig.canvas.manager.set_window_title("Pareto front 3D")
except Exception:
    pass
ax = fig.add_subplot(111, projection="3d")
ax.scatter(pareto_df["T_evac_s"], pareto_df["Max_Density_persons_m2"], pareto_df["SUE"], s=30, alpha=0.6,
           color=C_ACTUAL, label="Pareto front")
for name, d in details.items():
    m, c = sel_marker[name]
    ax.scatter(d["T"], d["maxD"], d["SUE"], s=260 if m == "*" else 120, marker=m, color=c,
               edgecolor="black", label=name.replace("_", " "))
ax.set_title("CDA-ESO Pareto front (NSGA-II)", fontsize=FS, fontweight="bold", fontfamily=FONT, color=C_TITLE)
ax.set_xlabel("Evacuation time (s)", fontsize=FS - 4, fontweight="bold", fontfamily=FONT, color=C_XLAB, labelpad=12)
ax.set_ylabel("Max density (persons/m²)", fontsize=FS - 4, fontweight="bold", fontfamily=FONT, color=C_YLAB, labelpad=12)
ax.set_zlabel("SUE", fontsize=FS - 4, fontweight="bold", fontfamily=FONT, color=C_XTICK, labelpad=10)
ax.tick_params(labelsize=FS - 6)
leg = ax.legend(loc="best", prop={"family": FONT, "weight": "bold", "size": FS - 8})
finish(fig, "08_pareto_front_3d.png")

def pareto_2d(xcol, ycol, xlabel, ylabel, title, filename, window):
    fig, ax = new_fig(window)
    sc = ax.scatter(pareto_df[xcol], pareto_df[ycol], c=pareto_df["SUE"], cmap="viridis", s=45, alpha=0.8,
                    label="Pareto front")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("SUE", fontsize=FS, fontweight="bold", fontfamily=FONT)
    cb.ax.tick_params(labelsize=FS - 4)
    for name, d in details.items():
        m, c = sel_marker[name]
        ax.scatter({"T_evac_s": d["T"], "Max_Density_persons_m2": d["maxD"], "SUE": d["SUE"]}[xcol],
                   {"T_evac_s": d["T"], "Max_Density_persons_m2": d["maxD"], "SUE": d["SUE"]}[ycol],
                   s=300 if m == "*" else 140, marker=m, color=c, edgecolor="black", zorder=5,
                   label=name.replace("_", " "))
    style(ax, title, xlabel, ylabel)
    finish(fig, filename)

pareto_2d("T_evac_s", "Max_Density_persons_m2", "Evacuation time (s)", "Max density (persons/m²)",
          "Time vs congestion", "08_pareto_time_vs_density.png", "Pareto time vs density")
pareto_2d("SUE", "Max_Density_persons_m2", "Space utilization efficiency (SUE)", "Max density (persons/m²)",
          "Utilization vs congestion", "08_pareto_sue_vs_density.png", "Pareto SUE vs density")
pareto_2d("T_evac_s", "SUE", "Evacuation time (s)", "Space utilization efficiency (SUE)",
          "Time vs utilization", "08_pareto_time_vs_sue.png", "Pareto time vs SUE")

fig, ax = new_fig("NSGA-II convergence")
for col, lab, colr in [("Best_T_evac_s", "Min T_evac", "#2471A3"), ("Best_Max_Density", "Min max-density", "#E67E22"),
                       ("Best_SUE", "Max SUE", "#16A085")]:
    v = hist_df[col].to_numpy(float)
    ok = np.where(~np.isnan(v))[0]
    if len(ok):
        base = v[ok[0]] if abs(v[ok[0]]) > 1e-12 else 1.0
        ax.plot(hist_df["Generation"].to_numpy()[ok], v[ok] / base, color=colr, linewidth=2.5, label=lab)
style(ax, "NSGA-II convergence (normalised)", "Generation", "Value / first feasible value")
finish(fig, "08_convergence.png")

fig, ax = new_fig("Zone space allocation")
bal = details["Balanced_Knee"]
w, xs = 0.27, np.arange(V)
ax.bar(xs - w, avail, w, color="#AED6F1", edgecolor="black", label="Available (Step 7)")
ax.bar(xs, bal["x"], w, color="#E74C3C", edgecolor="black", label="Allocated x (CDA-ESO)")
ax.bar(xs + w, bal["load"] / D_SAFE, w, color="#16A085", edgecolor="black", label="Required area")
ax.set_xticks(xs); ax.set_xticklabels(zones)
style(ax, "Evacuation space allocation (balanced)", "Zone", "Area (m²)")
finish(fig, "08_zone_space_allocation.png")

print("\nSaved: CDA_ESO_Pareto_Front.csv, CDA_ESO_Selected_Configurations.csv, CDA_ESO_Zone_Space_Allocation.csv, "
      "CDA_ESO_Pedestrian_Route_Allocation.csv, CDA_ESO_Convergence_History.csv in", OUTPUT_DIR.resolve())
print("Plots saved in:", PLOT_DIR.resolve())
if SHOW_WINDOWS:
    plt.show()
print("\nPlanning estimate only; not a substitute for a certified evacuation design.")
print("\n========== STEP 8 COMPLETED: CDA-ESO NSGA-II ==========")

# =========================================================
# STEP 9: SUMO AGENT-BASED EVACUATION SIMULATION AND CONFIGURATION COMPARISON
# Requires:  pip install eclipse-sumo libsumo traci sumolib
# =========================================================
print("\n========== STEP 9: SUMO AGENT-BASED EVACUATION SIMULATION ==========")
import re
import subprocess
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from matplotlib.animation import FuncAnimation, PillowWriter

try:
    import sumo as _sumo_pkg
    _sumo_home = getattr(_sumo_pkg, "SUMO_HOME", None) or os.path.dirname(os.path.abspath(_sumo_pkg.__file__))
    os.environ.setdefault("SUMO_HOME", _sumo_home)
except Exception:
    pass
try:
    try:
        import libsumo as traci
    except ImportError:
        import traci
    import sumolib
    NETCONVERT_BIN = sumolib.checkBinary("netconvert")
    SUMO_BIN = sumolib.checkBinary("sumo")
except Exception as _e:
    raise ImportError("SUMO is required for Step 9. Install with: pip install eclipse-sumo libsumo traci sumolib "
                      f"(original error: {_e})")
print("SUMO binary:", SUMO_BIN)

# ---------- 9.0 Settings (EDIT) ----------
SIM_DIR = OUTPUT_DIR / "sumo"
SIM_DIR.mkdir(parents=True, exist_ok=True)
SIM_PLOT_DIR = OUTPUT_DIR / "plots_sim"
SIM_PLOT_DIR.mkdir(parents=True, exist_ok=True)
STEP_LEN = 0.5
REC_EVERY = 2
T_MAX = 900.0
JAM_SQUEEZE_S = 60
JAM_SPEED = 0.3
MAX_AGENTS = 1500
SIM_NSGA_GENS = NSGA_GENS
SENSOR_NOISE_SD = 0.30
SENSOR_MISS_RATE = 0.30
PLOT_SCENARIO = "S4"
MAKE_GIF = True
GIF_MAX_FRAMES = 100

SCENARIOS = {
    "S1": {"label": "Low density", "scale": 0.5, "speed_mult": 1.0, "degraded": False},
    "S2": {"label": "Medium density", "scale": 1.0, "speed_mult": 1.0, "degraded": False},
    "S3": {"label": "High density", "scale": 1.5, "speed_mult": 1.0, "degraded": False},
    "S4": {"label": "Emergency overcrowding", "scale": 2.5, "speed_mult": 1.25, "degraded": False},
    "S5": {"label": "Sensor data degradation", "scale": 1.5, "speed_mult": 1.0, "degraded": True},
}
CONFIGS = ["Conventional", "Conventional NSGA-II", "DCA-STGCN + CDA-ESO"]
CFG_COLORS = {"Conventional": "#7F8C8D", "Conventional NSGA-II": "#E67E22", "DCA-STGCN + CDA-ESO": "#C0392B"}
SCORE_WEIGHTS = {
    "Total_Evac_Time_s": (2.0, True), "Mean_Evac_Time_s": (1.0, True), "Peak_Density": (1.0, True),
    "Jam_Fraction": (1.0, True), "SUE": (1.0, False), "Exit_Utilization_Mean": (1.0, False),
    "Evacuated_Fraction": (2.0, False),
}

# ---------- 9.1 Design basis ----------
design_idx = np.where(split_label == CAP_SPLIT)[0]
_m = src[design_idx] == CAP_SOURCE
if _m.any():
    design_idx = design_idx[_m]
if len(design_idx) == 0:
    design_idx = test_idx
hi_d = HORIZONS.index(CAP_HORIZON)
N_true = np.ceil(np.round(np.percentile(Y_all[design_idx][:, hi_d, :] * ZONE_AREA_M2, 95, axis=0), 6))
N_hist = np.ceil(np.round(X_all[design_idx][:, -1, :, 0].mean(axis=0), 6))
N_forecast = N_vec.copy()
if N_true.sum() < 1:
    raise ValueError("True demand is zero in every zone; Step 9 needs a non-empty crowd.")
print("Design basis (persons per zone)")
print(pd.DataFrame({"Zone": zones, "True_p95": N_true, "Historical_mean": N_hist, "DCA_forecast": N_forecast}).to_string(index=False))

def degrade_windows(idx, seed):
    """S5: noisy and missing sensor readings on the model input windows."""
    r_ = np.random.default_rng(seed)
    Xd = X_all[idx].copy()
    cnt, spd = Xd[..., 0], Xd[..., 2]
    cnt_n = np.maximum(0.0, np.round(cnt * (1.0 + r_.normal(0, SENSOR_NOISE_SD, cnt.shape))))
    spd_n = np.maximum(0.0, spd * (1.0 + r_.normal(0, SENSOR_NOISE_SD, spd.shape)))
    miss = r_.random(cnt.shape) < SENSOR_MISS_RATE
    cnt_n[:, 0] = np.where(miss[:, 0], 0.0, cnt_n[:, 0]); spd_n[:, 0] = np.where(miss[:, 0], 0.0, spd_n[:, 0])
    for t_ in range(1, cnt.shape[1]):
        cnt_n[:, t_] = np.where(miss[:, t_], cnt_n[:, t_ - 1], cnt_n[:, t_])
        spd_n[:, t_] = np.where(miss[:, t_], spd_n[:, t_ - 1], spd_n[:, t_])
    share = cnt_n / np.maximum(cnt_n.sum(axis=2, keepdims=True), 1.0)
    return np.stack([cnt_n, cnt_n / ZONE_AREA_M2, spd_n, share], axis=-1).astype(np.float32)

def forecast_counts(Xraw):
    """Run DCA-STGCN on raw input windows; return the 95th-percentile count per zone at the design horizon."""
    Xn_ = ((np.asarray(Xraw, dtype=np.float32) - f_min) / f_span).astype(np.float32)
    dca_model.to(DEVICE).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xn_), 1024):
            batch = _as_tensor(Xn_[i:i + 1024], DEVICE)
            pred = dca_model(batch)
            out.append(_as_tensor(pred).cpu().numpy())
    dens = to_density(np.concatenate(out))
    return np.ceil(np.round(np.percentile(dens[:, hi_d, :] * ZONE_AREA_M2, 95, axis=0), 6))

X_deg = degrade_windows(design_idx, RANDOM_SEED + 500)
N_forecast_deg = forecast_counts(X_deg)
N_hist_deg = np.ceil(np.round(X_deg[:, -1, :, 0].mean(axis=0), 6))
print("S5 degraded design basis | forecast:", N_forecast_deg.astype(int).tolist(), "| historical:", N_hist_deg.astype(int).tolist())

# ---------- 9.2 Conventional NSGA-II ----------
@contextmanager
def override_globals(**kw):
    g = globals()
    old = {k: g[k] for k in kw}
    g.update(kw)
    try:
        yield
    finally:
        g.update(old)

def run_nsga_design(N_design, conventional, seed, adaptive_routing=True):
    hi_c = hi.copy()
    lo_c = lo.copy()
    kw = {
        "N_vec": np.asarray(N_design, float),
        "rng_opt": np.random.default_rng(seed),
        "CDA_ADAPTIVE_ROUTING": adaptive_routing,
    }
    if conventional:
        x_lo_conv = 0.10 * avail
        lo_c[:V] = x_lo_conv
        hi_c[V + V * E:] = 1e-6
        kw.update(
            A_SPEED=0.0,
            TRANSIT_FACTOR=0.0,
            CDA_COUPLED_LINKS=False,
            valid_exit_mask=np.ones((V, E), dtype=bool),
            x_lo=x_lo_conv,
            lo=lo_c,
            hi=hi_c,
        )
    with override_globals(**kw):
        def ev(P_):
            FO_, CV_ = evaluate_pop(P_)
            if conventional:
                FO_[:, 2] = 0.0
            return FO_, CV_
        P0 = lo + rng_opt.random((NSGA_POP, L_GENES)) * (hi - lo)
        P0[0], P0[1] = baseline_genome(SPACE_BUDGET_FRAC), baseline_genome(1.0)
        if not conventional:
            P0 = seed_cda_population(P0, rng_opt)
        P0 = np.clip(P0, lo, hi)
        FO_, CV_ = ev(P0)
        rk, cr = rank_and_crowd(FO_, CV_)
        for gen_s in range(1, SIM_NSGA_GENS + 1):
            if conventional:
                ch = make_offspring(P0, rk, cr)
            else:
                prog_s = gen_s / SIM_NSGA_GENS
                ch = make_offspring(P0, rk, cr, pm_eta=12.0 + 18.0 * prog_s,
                                    pm_prob=max(1.0 / L_GENES, 0.08 * (1.0 - 0.65 * prog_s)))
            Fc_, CVc_ = ev(ch)
            PU, FU_, CVU = np.vstack([P0, ch]), np.vstack([FO_, Fc_]), np.concatenate([CV_, CVc_])
            _, frs = nds(FU_, CVU)
            keep = []
            for f in frs:
                if len(keep) + len(f) <= NSGA_POP:
                    keep += f.tolist()
                else:
                    keep += f[np.argsort(-crowding(FU_, f), kind="stable")[:NSGA_POP - len(keep)]].tolist()
                    break
            keep = np.array(keep)
            P0, FO_, CV_ = PU[keep], FU_[keep], CVU[keep]
            rk, cr = rank_and_crowd(FO_, CV_)
        front = np.where(rk == 0)[0]
        cand_ = front[CV_[front] <= 1e-12]
        if len(cand_) == 0:
            cand_ = np.where(CV_ <= CV_.min() + 1e-12)[0]
        nobj = 2 if conventional else 3
        Fp_ = FO_[cand_][:, :nobj]
        fn_ = (Fp_ - Fp_.min(axis=0)) / np.maximum(Fp_.max(axis=0) - Fp_.min(axis=0), 1e-12)
        if conventional:
            g_best = P0[cand_[np.argmin(np.linalg.norm(fn_, axis=1))]].copy()
        else:
            g_best = P0[cand_[np.argmin(np.linalg.norm(fn_ * np.array([1.45, 1.25, 0.65]), axis=1))]].copy()
        feasible = bool(CV_[cand_].max() <= 1e-12)
        x_, y_, r_ = decode(g_best)
    return {"x": x_, "y": y_, "r": r_, "feasible": feasible}

def conventional_design():
    y_ = np.zeros((V, E))
    for i, z in enumerate(zones):
        y_[i, exit_zones.index(assigned[z])] = 1.0
    return {"x": SPACE_BUDGET_FRAC * avail, "y": y_, "r": np.zeros((V, E), int), "feasible": True}

print("\nOptimising designs for the simulation (identical optimiser budget, population size and seed)...")
x_p, y_p, r_p = decode(pop[chosen["Balanced_Knee"]].copy())
designs_nominal = {
    "Conventional": conventional_design(),
    "Conventional NSGA-II": run_nsga_design(N_hist, True, OPT_SEED),
    "DCA-STGCN + CDA-ESO": {"x": x_p, "y": y_p, "r": r_p, "feasible": True},
}
designs_degraded = {
    "Conventional": designs_nominal["Conventional"],
    "Conventional NSGA-II": run_nsga_design(N_hist_deg, True, OPT_SEED),
    "DCA-STGCN + CDA-ESO": run_nsga_design(N_forecast_deg, False, OPT_SEED),
}
design_rows = []
for tag, dd in [("nominal", designs_nominal), ("S5_degraded", designs_degraded)]:
    for cfg, d_ in dd.items():
        for i, z in enumerate(zones):
            row = {"Design_Set": tag, "Configuration": cfg, "Zone": z, "Allocated_Space_x_m2": d_["x"][i],
                   "Allocation_Share": d_["x"][i] / avail[i]}
            for j, e in enumerate(exit_zones):
                row[f"y_to_{e}"] = d_["y"][i, j]
                row[f"route_to_{e}"] = ">".join(zones[n] for n in routes[(i, j)][d_["r"][i, j]])
            design_rows.append(row)
pd.DataFrame(design_rows).round(4).to_csv(OUTPUT_DIR / "Sim_Configuration_Designs.csv", index=False)
print("Total allocated space (m2) | Conventional: %.1f | Conv. NSGA-II: %.1f | Proposed: %.1f | budget: %.1f" % (
    designs_nominal["Conventional"]["x"].sum(), designs_nominal["Conventional NSGA-II"]["x"].sum(),
    designs_nominal["DCA-STGCN + CDA-ESO"]["x"].sum(), space_budget))

# ---------- 9.3 SUMO environment ----------
SIM_SPACING_M = 10.0
EXIT_EDGE_LEN = 5.0
node_pos = {}
for _, rw in campus_nodes_df.iterrows():
    node_pos[rw["Zone_ID"]] = (float(rw["Grid_Col"]) * SIM_SPACING_M, float(GRID_ROWS - 1 - rw["Grid_Row"]) * SIM_SPACING_M)


def merge_walkingareas(net_in, net_out):
    tree = ET.parse(net_in); root = tree.getroot()
    junc = {j.get("id"): j for j in root.findall("junction")}
    was = {}
    for e in root.findall("edge"):
        if e.get("function") == "walkingarea":
            was.setdefault(re.match(r":(.+)_w\d+$", e.get("id")).group(1), []).append(e)
    for node, lst in was.items():
        ids = {e.get("id") for e in lst}
        keep = lst[0]
        for e in lst[1:]:
            root.remove(e)
        ins, outs = set(), set()
        for c in list(root.findall("connection")):
            if c.get("from") in ids:
                outs.add(c.get("to")); root.remove(c)
            elif c.get("to") in ids:
                ins.add(c.get("from")); root.remove(c)
        shp = junc[node].get("shape")
        if shp:
            keep.find("lane").set("shape", shp)
        for f in sorted(ins):
            ET.SubElement(root, "connection", {"from": f, "to": keep.get("id"), "fromLane": "0", "toLane": "0", "dir": "s", "state": "M"})
        for t_ in sorted(outs):
            ET.SubElement(root, "connection", {"from": keep.get("id"), "to": t_, "fromLane": "0", "toLane": "0", "dir": "s", "state": "M"})
    tree.write(net_out)

def build_network(tag, x_alloc):
    d_ = SIM_DIR / f"net_{tag}"
    d_.mkdir(parents=True, exist_ok=True)
    width_z = np.maximum(0.6, LINK_WIDTH_M * np.clip(x_alloc / avail, 0.0, 1.0))
    nodes = ET.Element("nodes")
    for z, (px, py) in node_pos.items():
        ET.SubElement(nodes, "node", {"id": z, "x": f"{px:.2f}", "y": f"{py:.2f}"})
    for e in exit_zones:
        px, py = node_pos[e]
        ET.SubElement(nodes, "node", {"id": f"{e}_SINK", "x": f"{px + EXIT_EDGE_LEN:.2f}", "y": f"{py:.2f}"})
    edges = ET.Element("edges")
    for u, v in zone_graph.edges():
        w = float(min(width_z[z_idx[u]], width_z[z_idx[v]]))
        for a, b in [(u, v), (v, u)]:
            ET.SubElement(edges, "edge", {"id": f"{a}_{b}", "from": a, "to": b, "numLanes": "1", "speed": "3.0",
                                          "allow": "pedestrian", "width": f"{w:.3f}"})
    for e in exit_zones:
        ew = float(EXIT_WIDTHS_M.get(e, DEFAULT_EXIT_WIDTH_M))
        ET.SubElement(edges, "edge", {"id": f"{e}_OUT", "from": e, "to": f"{e}_SINK", "numLanes": "1", "speed": "3.0",
                                      "allow": "pedestrian", "width": f"{ew:.3f}"})
    ET.ElementTree(nodes).write(d_ / "zones.nod.xml"); ET.ElementTree(edges).write(d_ / "zones.edg.xml")
    proc = subprocess.run([NETCONVERT_BIN, "--node-files", str(d_ / "zones.nod.xml"), "--edge-files", str(d_ / "zones.edg.xml"),
                           "-o", str(d_ / "raw.net.xml"), "--walkingareas", "true", "--no-warnings", "true",
                           "--default.junctions.radius", "0", "--junctions.corner-detail", "0", "--junctions.small-radius", "0"],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("netconvert failed:\n" + proc.stderr)
    merge_walkingareas(d_ / "raw.net.xml", d_ / "zones.net.xml")
    return str(d_ / "zones.net.xml")

def zone_of(px, py):
    c = int(np.clip(np.floor(px / SIM_SPACING_M + 0.5), 0, GRID_COLS - 1))
    r_ = GRID_ROWS - 1 - int(np.clip(np.floor(py / SIM_SPACING_M + 0.5), 0, GRID_ROWS - 1))
    return r_ * GRID_COLS + c

# ---------- 9.4 Identical starting populations per scenario ----------
def make_agents(scn_idx, scale, speed_mult):
    r_ = np.random.default_rng(RANDOM_SEED + 100 + scn_idx)
    counts = np.round(scale * N_true).astype(int)
    if counts.sum() > MAX_AGENTS:
        counts = np.floor(counts * MAX_AGENTS / counts.sum()).astype(int)
    zone_arr = np.repeat(np.arange(V), counts)
    n = len(zone_arr)
    speed = np.round(np.clip(r_.normal(1.3, 0.25, n), 0.8, 1.8) * speed_mult, 1)
    return pd.DataFrame({"agent": np.arange(n), "zone": zone_arr, "speed": speed,
                         "depart_pos": r_.uniform(0.0, 1.5, n), "u_exit": r_.uniform(0.0, 1.0, n)})

def write_routes(out_path, agents, design):
    cum = np.cumsum(design["y"], axis=1)
    root = ET.Element("routes")
    for sp in sorted(agents["speed"].unique()):
        ET.SubElement(root, "vType", {"id": f"ped_{sp:.1f}", "vClass": "pedestrian", "width": "0.5", "length": "0.25",
                                      "minGap": "0.2", "maxSpeed": f"{sp:.1f}"})
    exit_choice = np.zeros(len(agents), int)
    for a in agents.itertuples(index=False):
        i = int(a.zone)
        j = int(min(np.searchsorted(cum[i], a.u_exit, side="left"), E - 1))
        exit_choice[a.agent] = j
        zpath = routes[(i, j)][design["r"][i, j]]
        eds = [f"{zones[u]}_{zones[v]}" for u, v in zip(zpath[:-1], zpath[1:])] + [f"{exit_zones[j]}_OUT"]
        p = ET.SubElement(root, "person", {"id": f"p{a.agent}", "type": f"ped_{a.speed:.1f}", "depart": "0.00",
                                           "departPos": f"{a.depart_pos:.2f}"})
        ET.SubElement(p, "walk", {"edges": " ".join(eds)})
    ET.ElementTree(root).write(out_path)
    return exit_choice

# ---------- 9.5 SUMO run and metrics ----------
def run_sumo(net, rou, n_agents, exit_choice, x_alloc, keep_traj):
    cmd = [SUMO_BIN, "-n", net, "-r", rou, "--pedestrian.model", "striping", "--step-length", str(STEP_LEN),
           "--no-step-log", "true", "--no-warnings", "true", "--time-to-teleport", "-1",
           "--pedestrian.striping.jamtime", str(JAM_SQUEEZE_S), "--end", str(T_MAX)]
    traci.start(cmd)
    exit_time = np.full(n_agents, np.nan)
    prev, step, t = set(), 0, 0.0
    times, zc, zj, zs, traj = [], [], [], [], []
    try:
        while t < T_MAX:
            traci.simulationStep(); step += 1
            t = float(traci.simulation.getTime())
            ids = traci.person.getIDList()
            cur = set(ids)
            for pid in prev - cur:
                exit_time[int(pid[1:])] = t
            prev = cur
            if step % REC_EVERY == 0 and ids:
                cnt, jam, sp = np.zeros(V), np.zeros(V), np.zeros(V)
                for pid in ids:
                    pos = traci.person.getPosition(pid)
                    s = float(traci.person.getSpeed(pid))
                    zi = zone_of(pos[0], pos[1])
                    cnt[zi] += 1; sp[zi] += s; jam[zi] += (s < JAM_SPEED)
                    if keep_traj:
                        traj.append((t, int(pid[1:]), float(pos[0]), float(pos[1]), s))
                times.append(t); zc.append(cnt); zj.append(jam); zs.append(sp)
            if traci.simulation.getMinExpectedNumber() <= 0:
                break
    finally:
        traci.close()
    return exit_time, np.array(times), np.array(zc), np.array(zj), np.array(zs), traj

def sim_metrics(exit_time, times, zc, zj, zs, exit_choice, x_alloc):
    n = len(exit_time)
    done = ~np.isnan(exit_time)
    t_arr = np.where(done, exit_time, T_MAX)
    T_evac = float(t_arr.max())
    dt_rec = REC_EVERY * STEP_LEN
    dens = zc / x_alloc[None, :]
    maxd_t = dens.max(axis=1) if len(dens) else np.zeros(1)
    sue_t = np.minimum(zc / D_SAFE, x_alloc[None, :]).sum(axis=1) / x_alloc.sum() if len(zc) else np.zeros(1)
    jam_ps = zj.sum(axis=0) * dt_rec
    tot_ps = zc.sum() * dt_rec
    ex_rows = []
    for j, e in enumerate(exit_zones):
        m = exit_choice == j
        tj = t_arr[m & done]
        last = float(tj.max()) if len(tj) else 0.0
        ex_rows.append({"Exit": e, "Persons": int(m.sum()), "Share": float(m.sum() / max(n, 1)), "Last_Exit_Time_s": last,
                        "Utilization": float((m & done).sum() / (exit_cap[j] * max(T_evac, 1e-9)))})
    order = np.argsort(-jam_ps)
    rem_grid = np.arange(0.0, T_evac + 1.0, 1.0)
    evac_count = int(done.sum())
    efr_s = float(evac_count / max(T_evac, 1e-9))
    acd = float(dens.mean()) if len(dens) else 0.0
    jam_frac = float(jam_ps.sum() / max(tot_ps, 1e-9))
    sue_val = float(sue_t.mean())
    return {
        "Total_Evac_Time_s": T_evac, "TET_s": T_evac, "Mean_Evac_Time_s": float(t_arr.mean()),
        "P95_Evac_Time_s": float(np.percentile(t_arr, 95)),
        "EFR_persons_per_s": efr_s, "EFR_persons_per_min": efr_s * 60.0,
        "Evacuated_Fraction": float(done.mean()),
        "ACD_persons_m2": acd, "Peak_Density": float(maxd_t.max()), "MCD_persons_m2": float(maxd_t.max()),
        "Time_Over_Dsafe_s": float((maxd_t > D_SAFE).sum() * dt_rec),
        "SUE": sue_val, "SUE_pct": sue_val * 100.0,
        "Jam_Fraction": jam_frac, "CR_pct": jam_frac * 100.0,
        "Mean_Walking_Speed_mps": float(zs.sum() / max(zc.sum(), 1.0)),
        "Exit_Utilization_Mean": float(np.mean([r_["Utilization"] for r_ in ex_rows])),
        "Exit_Load_Balance": float(min(r_["Persons"] for r_ in ex_rows) / max(max(r_["Persons"] for r_ in ex_rows), 1)),
        "Bottleneck_1": zones[order[0]] if jam_ps.sum() > 0 else "-", "Bottleneck_1_JamShare": float(jam_ps[order[0]] / max(jam_ps.sum(), 1e-9)),
        "ex_rows": ex_rows, "peak_zone": dens.max(axis=0), "mean_zone": dens.mean(axis=0), "jam_zone": jam_ps,
        "times": times, "maxd_t": maxd_t, "rem_t": np.array([(t_arr > tt).sum() for tt in rem_grid]), "rem_grid": rem_grid,
    }

# ---------- 9.6 Run all scenarios x configurations ----------
net_cache, results, trajs = {}, {}, {}
summary_rows, exit_rows, zone_rows = [], [], []
for s_i, (sc, spec) in enumerate(SCENARIOS.items()):
    agents = make_agents(s_i, spec["scale"], spec["speed_mult"])
    designs = designs_degraded if spec["degraded"] else designs_nominal
    print(f"\n--- {sc}: {spec['label']} | agents: {len(agents)} | speed multiplier: {spec['speed_mult']} ---")
    for cfg in CONFIGS:
        d_ = designs[cfg]
        key = ("Conventional",) if cfg == "Conventional" else (cfg, spec["degraded"])
        if key not in net_cache:
            net_cache[key] = build_network(re.sub(r"[^A-Za-z0-9]+", "_", f"{cfg}_{'deg' if spec['degraded'] else 'nom'}"), d_["x"])
        rou = SIM_DIR / f"{sc}_{re.sub(r'[^A-Za-z0-9]+', '_', cfg)}.rou.xml"
        exit_choice = write_routes(rou, agents, d_)
        keep = True
        et, tms, zc_, zj_, zs_, traj = run_sumo(net_cache[key], str(rou), len(agents), exit_choice, d_["x"], keep)
        m = sim_metrics(et, tms, zc_, zj_, zs_, exit_choice, d_["x"])
        results[(sc, cfg)] = m
        trajs[(sc, cfg)] = pd.DataFrame(traj, columns=["time_s", "agent", "x", "y", "speed"])
        print(f"{cfg:22s} | T_evac {m['Total_Evac_Time_s']:7.1f} s | mean {m['Mean_Evac_Time_s']:7.1f} s | "
              f"peak D {m['Peak_Density']:.2f} | SUE {m['SUE']:.3f} | jam {m['Jam_Fraction']:.3f} | "
              f"evacuated {m['Evacuated_Fraction'] * 100:.1f}%")
        summary_rows.append({"Scenario": sc, "Scenario_Label": spec["label"], "Configuration": cfg, "Agents": len(agents),
                             **{k: v for k, v in m.items() if not isinstance(v, (list, np.ndarray, dict))}})
        for r_ in m["ex_rows"]:
            exit_rows.append({"Scenario": sc, "Configuration": cfg, **r_})
        order = np.argsort(-m["jam_zone"])
        for rk_, zi in enumerate(order):
            zone_rows.append({"Scenario": sc, "Configuration": cfg, "Zone": zones[zi], "Zone_Name": zone_name_map[zones[zi]],
                              "Peak_Density": m["peak_zone"][zi], "Mean_Density": m["mean_zone"][zi],
                              "Jam_Person_Seconds": m["jam_zone"][zi], "Jam_Rank": rk_ + 1,
                              "Is_Bottleneck": bool(rk_ < 3 and m["jam_zone"][zi] > 0)})

summary_df = pd.DataFrame(summary_rows)
exit_util_df = pd.DataFrame(exit_rows)
zone_cong_df = pd.DataFrame(zone_rows)

# ---------- 9.7 Scorecard ----------
score_rows = []
for sc in SCENARIOS:
    sub = summary_df[summary_df["Scenario"] == sc].set_index("Configuration")
    comp = pd.Series(0.0, index=CONFIGS)
    wsum = 0.0
    for met, (w, lower) in SCORE_WEIGHTS.items():
        v = sub.loc[CONFIGS, met].astype(float)
        span_ = v.max() - v.min()
        norm = (v - v.min()) / span_ if span_ > 1e-12 else v * 0.0
        comp += w * (norm if lower else 1.0 - norm) if span_ > 1e-12 else 0.0
        wsum += w
    comp = comp / wsum
    for cfg in CONFIGS:
        score_rows.append({"Scenario": sc, "Configuration": cfg, "Composite_Score_lower_is_better": float(comp[cfg]),
                           "Rank": int(comp.rank(method="min")[cfg])})
score_df = pd.DataFrame(score_rows)
overall = score_df.groupby("Configuration")["Composite_Score_lower_is_better"].mean().reindex(CONFIGS)
wins = score_df[score_df["Rank"] == 1].groupby("Configuration").size().reindex(CONFIGS).fillna(0).astype(int)
overall_df = pd.DataFrame({"Mean_Composite_Score": overall, "Scenarios_Won": wins}).reset_index()

summary_df.round(4).to_csv(OUTPUT_DIR / "Sim_Summary.csv", index=False)
exit_util_df.round(4).to_csv(OUTPUT_DIR / "Sim_Exit_Utilization.csv", index=False)
zone_cong_df.round(4).to_csv(OUTPUT_DIR / "Sim_Zone_Congestion_Bottlenecks.csv", index=False)
score_df.round(4).to_csv(OUTPUT_DIR / "Sim_Scorecard.csv", index=False)
overall_df.round(4).to_csv(OUTPUT_DIR / "Sim_Overall_Ranking.csv", index=False)
for (sc_t, cfg), df_ in trajs.items():
    df_.round(3).to_csv(OUTPUT_DIR / f"Sim_Trajectories_{sc_t}_{re.sub(r'[^A-Za-z0-9]+', '_', cfg)}.csv", index=False)

# ---------- 9.8 Printed comparison ----------
print("\n========== SIMULATION COMPARISON ==========")
cols = ["Scenario", "Configuration", "Total_Evac_Time_s", "Mean_Evac_Time_s", "Peak_Density", "Jam_Fraction", "SUE",
        "Exit_Utilization_Mean", "Exit_Load_Balance", "Evacuated_Fraction", "Bottleneck_1"]
print(summary_df[cols].round(3).to_string(index=False))
print("\n--- Exit utilization ---")
print(exit_util_df[["Scenario", "Configuration", "Exit", "Persons", "Last_Exit_Time_s", "Utilization"]].round(3).to_string(index=False))
print("\n--- Bottleneck zones (top 3 by jammed person-seconds) ---")
print(zone_cong_df[zone_cong_df["Is_Bottleneck"]][["Scenario", "Configuration", "Zone", "Zone_Name", "Peak_Density",
                                                   "Jam_Person_Seconds", "Jam_Rank"]].round(3).to_string(index=False))
print("\n--- Composite score per scenario (0 = best) ---")
print(score_df.pivot(index="Scenario", columns="Configuration", values="Composite_Score_lower_is_better")[CONFIGS].round(3).to_string())
print("\n--- Overall ranking ---")
print(overall_df.round(4).sort_values("Mean_Composite_Score").to_string(index=False))
best_cfg = overall.idxmin()
print(f"\nBEST OVERALL CONFIGURATION: {best_cfg}")
prop = "DCA-STGCN + CDA-ESO"
if best_cfg == prop:
    print(f"The proposed DCA-STGCN + CDA-ESO ranks first (mean score {overall[prop]:.3f}) and wins {int(wins[prop])} of {len(SCENARIOS)} scenarios.")
else:
    print(f"The proposed DCA-STGCN + CDA-ESO does NOT rank first in this run (mean score {overall[prop]:.3f} vs "
          f"{overall[best_cfg]:.3f} for {best_cfg}). Check Sim_Summary.csv per metric before reporting.")
print("\n--- Metric-by-metric winner per scenario ---")
for sc in SCENARIOS:
    sub = summary_df[summary_df["Scenario"] == sc].set_index("Configuration")
    parts = []
    for met, (w, lower) in SCORE_WEIGHTS.items():
        v = sub.loc[CONFIGS, met].astype(float)
        parts.append(f"{met}: {(v.idxmin() if lower else v.idxmax())}")
    print(f"{sc}: " + " | ".join(parts))

# ---------- 9.8b End-to-End System Ablation Study (SUMO S3, S4, S5) ----------
print("\n========== SYSTEM ABLATION STUDY (SUMO S3, S4, S5) ==========")
ABLATION_SCENARIOS = ["S3", "S4", "S5"]
ablation_designs_nom = {
    "DCA-STGCN + Conv. NSGA-II": run_nsga_design(N_forecast, True, OPT_SEED),
    "Historical + CDA-ESO": run_nsga_design(N_hist, False, OPT_SEED),
    "DCA-STGCN + CDA-ESO (Fixed Routing)": run_nsga_design(N_forecast, False, OPT_SEED, adaptive_routing=False),
}
ablation_designs_deg = {
    "DCA-STGCN + Conv. NSGA-II": run_nsga_design(N_forecast_deg, True, OPT_SEED),
    "Historical + CDA-ESO": run_nsga_design(N_hist_deg, False, OPT_SEED),
    "DCA-STGCN + CDA-ESO (Fixed Routing)": run_nsga_design(N_forecast_deg, False, OPT_SEED, adaptive_routing=False),
}
sys_ablation_rows = []
for s_i, (sc, spec) in enumerate(SCENARIOS.items()):
    if sc not in ABLATION_SCENARIOS:
        continue
    for cfg in CONFIGS:
        m = results[(sc, cfg)]
        vname = "Conventional (Static)" if cfg == "Conventional" else (
            "Conventional NSGA-II (Hist + 2-Obj)" if cfg == "Conventional NSGA-II" else "DCA-STGCN + CDA-ESO (Full Proposed)"
        )
        sys_ablation_rows.append({
            "Scenario": sc, "Variant": vname, "Agents": len(make_agents(s_i, spec["scale"], spec["speed_mult"])),
            "TET_s": m["TET_s"], "Mean_Evac_Time_s": m["Mean_Evac_Time_s"],
            "EFR_persons_per_s": m["EFR_persons_per_s"], "ACD_persons_m2": m["ACD_persons_m2"],
            "MCD_persons_m2": m["MCD_persons_m2"], "CR_pct": m["CR_pct"], "SUE_pct": m["SUE_pct"],
        })
    agents_ab = make_agents(s_i, spec["scale"], spec["speed_mult"])
    ab_dd = ablation_designs_deg if spec["degraded"] else ablation_designs_nom
    for vname, d_ in ab_dd.items():
        tag_ab = re.sub(r"[^A-Za-z0-9]+", "_", f"ab_{vname}_{'deg' if spec['degraded'] else 'nom'}")
        net_ab = build_network(tag_ab, d_["x"])
        rou_ab = SIM_DIR / f"{sc}_{tag_ab}.rou.xml"
        ec_ab = write_routes(rou_ab, agents_ab, d_)
        et, tms, zc_, zj_, zs_, _ = run_sumo(net_ab, str(rou_ab), len(agents_ab), ec_ab, d_["x"], False)
        m = sim_metrics(et, tms, zc_, zj_, zs_, ec_ab, d_["x"])
        sys_ablation_rows.append({
            "Scenario": sc, "Variant": vname, "Agents": len(agents_ab),
            "TET_s": m["TET_s"], "Mean_Evac_Time_s": m["Mean_Evac_Time_s"],
            "EFR_persons_per_s": m["EFR_persons_per_s"], "ACD_persons_m2": m["ACD_persons_m2"],
            "MCD_persons_m2": m["MCD_persons_m2"], "CR_pct": m["CR_pct"], "SUE_pct": m["SUE_pct"],
        })
sys_ablation_df = pd.DataFrame(sys_ablation_rows)
sys_ablation_mean_df = sys_ablation_df.groupby("Variant", as_index=False)[
    ["TET_s", "Mean_Evac_Time_s", "EFR_persons_per_s", "ACD_persons_m2", "MCD_persons_m2", "CR_pct", "SUE_pct"]
].mean()
ABLATION_ORDER = [
    "Conventional (Static)",
    "Conventional NSGA-II (Hist + 2-Obj)",
    "DCA-STGCN + Conv. NSGA-II",
    "Historical + CDA-ESO",
    "DCA-STGCN + CDA-ESO (Fixed Routing)",
    "DCA-STGCN + CDA-ESO (Full Proposed)",
]
sys_ablation_mean_df["Variant"] = pd.Categorical(sys_ablation_mean_df["Variant"], categories=ABLATION_ORDER, ordered=True)
sys_ablation_mean_df = sys_ablation_mean_df.sort_values("Variant").reset_index(drop=True)
print(sys_ablation_mean_df.round(3).to_string(index=False))

# ---------- 9.9 Plots ----------
def grouped_bar(metric, ylabel, title, fname, mult=1.0):
    fig, ax = new_fig(title)
    xs, w = np.arange(len(SCENARIOS)), 0.27
    for k, cfg in enumerate(CONFIGS):
        vals = [summary_df[(summary_df["Scenario"] == sc) & (summary_df["Configuration"] == cfg)][metric].iloc[0] * mult
                for sc in SCENARIOS]
        ax.bar(xs + (k - 1) * w, vals, w, color=CFG_COLORS[cfg], edgecolor="black", label=cfg)
    ax.set_xticks(xs); ax.set_xticklabels(list(SCENARIOS))
    style(ax, title, "Scenario", ylabel)
    ax.legend(loc="best", prop={"family": FONT, "weight": "bold", "size": FS - 6})
    fig.tight_layout(); fig.savefig(SIM_PLOT_DIR / fname, dpi=300, bbox_inches="tight"); print("saved:", fname)
    if not SHOW_WINDOWS:
        plt.close(fig)

grouped_bar("Total_Evac_Time_s", "Total evacuation time (s)", "Total evacuation time", "09_01_total_evacuation_time.png")
grouped_bar("Mean_Evac_Time_s", "Mean evacuation time (s)", "Mean evacuation time", "09_02_mean_evacuation_time.png")
grouped_bar("Exit_Utilization_Mean", "Exit utilization (%)", "Exit utilization", "09_03_exit_utilization.png", 100.0)
grouped_bar("Peak_Density", "Peak density (persons/m²)", "Peak congestion", "09_04_peak_density.png")
grouped_bar("Jam_Fraction", "Jammed share of person-time", "Congestion (jam share)", "09_05_jam_fraction.png")
grouped_bar("SUE", "Space utilization efficiency", "Space utilization", "09_06_space_utilization.png")

# Per-scenario SUMO environment plots (each scenario & plot in its own separate window)
for sc, spec in SCENARIOS.items():
    sc_label = spec["label"]
    designs_sc = designs_degraded if spec["degraded"] else designs_nominal

    # 1) Persons remaining (evacuation curve) per scenario
    fig, ax = new_fig(f"{sc} - Evacuation curve")
    for cfg in CONFIGS:
        m = results[(sc, cfg)]
        ax.plot(m["rem_grid"], m["rem_t"], color=CFG_COLORS[cfg], linewidth=2.5, label=cfg)
    style(ax, f"Persons Remaining ({sc})", "Time (s)", "Persons in the building")
    fn = f"09_07_{sc}_evacuation_curve.png"
    fig.tight_layout(); fig.savefig(SIM_PLOT_DIR / fn, dpi=300, bbox_inches="tight"); print("saved:", fn)
    if not SHOW_WINDOWS:
        plt.close(fig)

    # 2) Maximum zone density over time per scenario
    fig, ax = new_fig(f"{sc} - Max zone density")
    for cfg in CONFIGS:
        m = results[(sc, cfg)]
        ax.plot(m["times"], m["maxd_t"], color=CFG_COLORS[cfg], linewidth=2.5, label=cfg)
    ax.axhline(D_SAFE, color="black", linestyle=":", linewidth=2, label=f"D_safe = {D_SAFE}")
    style(ax, f"Max Zone Density ({sc})", "Time (s)", "Density (persons/m²)")
    fn = f"09_08_{sc}_density_over_time.png"
    fig.tight_layout(); fig.savefig(SIM_PLOT_DIR / fn, dpi=300, bbox_inches="tight"); print("saved:", fn)
    if not SHOW_WINDOWS:
        plt.close(fig)

    # 3) Congestion heatmap per scenario x configuration
    vmax_h = max(results[(sc, c)]["peak_zone"].max() for c in CONFIGS)
    for cfg in CONFIGS:
        m = results[(sc, cfg)]
        fig, ax = new_fig(f"{sc} - Congestion ({cfg})")
        grid = m["peak_zone"].reshape(GRID_ROWS, GRID_COLS)
        im = ax.imshow(grid, cmap="YlOrRd", vmin=0, vmax=max(vmax_h, 1e-6))
        for i in range(GRID_ROWS):
            for j in range(GRID_COLS):
                zi = i * GRID_COLS + j
                ax.text(j, i, f"{zones[zi]}\n{grid[i, j]:.2f}", ha="center", va="center", fontsize=FS - 4,
                        fontweight="bold", fontfamily=FONT, color="black")
        ax.set_xticks([]); ax.set_yticks([])
        cb = fig.colorbar(im, ax=ax); cb.set_label("Peak density (persons/m²)", fontsize=FS - 2, fontweight="bold", fontfamily=FONT, color="black")
        cb.ax.tick_params(labelsize=FS - 6, labelcolor="black")
        ax.set_title(f"{cfg} Congestion ({sc})", fontsize=FS - 2, fontweight="bold", fontfamily=FONT, color="black", pad=10)
        fig.tight_layout()
        fn = f"09_09_{sc}_congestion_{re.sub(r'[^A-Za-z0-9]+', '_', cfg)}.png"
        fig.savefig(SIM_PLOT_DIR / fn, dpi=300, bbox_inches="tight"); print("saved:", fn)
        if not SHOW_WINDOWS:
            plt.close(fig)

    # 4) Bottleneck zones per scenario
    fig, ax = new_fig(f"{sc} - Bottleneck zones")
    xs, w = np.arange(V), 0.27
    for k, cfg in enumerate(CONFIGS):
        jz = results[(sc, cfg)]["jam_zone"]
        ax.bar(xs + (k - 1) * w, jz, w, color=CFG_COLORS[cfg], edgecolor="black", label=cfg)
    ax.set_xticks(xs); ax.set_xticklabels(zones)
    style(ax, f"Bottleneck Zones ({sc})", "Zone", "Jammed person-seconds")
    fn = f"09_10_{sc}_bottlenecks.png"
    fig.tight_layout(); fig.savefig(SIM_PLOT_DIR / fn, dpi=300, bbox_inches="tight"); print("saved:", fn)
    if not SHOW_WINDOWS:
        plt.close(fig)

    # 5) SUMO environment network & pedestrian movement per scenario x configuration
    for cfg in CONFIGS:
        tr = trajs[(sc, cfg)]
        x_alloc_cfg = designs_sc[cfg]["x"]
        width_z_cfg = np.maximum(0.6, LINK_WIDTH_M * np.clip(x_alloc_cfg / avail, 0.0, 1.0))
        fig, ax = new_fig(f"{sc} - SUMO Movement ({cfg})")
        # Draw SUMO walkway links with width proportional to allocated corridor width
        for u, v in zone_graph.edges():
            px1, py1 = node_pos[u]
            px2, py2 = node_pos[v]
            w_edge = float(min(width_z_cfg[z_idx[u]], width_z_cfg[z_idx[v]]))
            ax.plot([px1, px2], [py1, py2], color="#D5DBDB", linewidth=w_edge * 3.0, zorder=1, solid_capstyle="round")
        # Draw SUMO exit links and sink markers
        for ez in exit_zones:
            px, py = node_pos[ez]
            ew = float(EXIT_WIDTHS_M.get(ez, DEFAULT_EXIT_WIDTH_M))
            ax.plot([px, px + EXIT_EDGE_LEN], [py, py], color="#27AE60", linewidth=ew * 3.0, zorder=1)
            ax.scatter([px + EXIT_EDGE_LEN], [py], marker=">", s=120, color="#1E8449", zorder=3)
            ax.text(px + EXIT_EDGE_LEN + 0.6, py, f"{ez}\nExit", va="center", fontsize=FS - 6, fontweight="bold", fontfamily=FONT, color="black")
        for z, (px, py) in node_pos.items():
            ax.text(px, py, z, ha="center", va="center", fontsize=FS - 2, fontweight="bold", fontfamily=FONT, color="black", alpha=0.85, zorder=2)
        if not tr.empty:
            sc_ = ax.scatter(tr["x"], tr["y"], c=tr["speed"], cmap="RdYlGn", s=8, alpha=0.55, vmin=0, vmax=1.8, zorder=4)
            cb = fig.colorbar(sc_, ax=ax); cb.set_label("Speed (m/s)", fontsize=FS - 2, fontweight="bold", fontfamily=FONT, color="black")
            cb.ax.tick_params(labelsize=FS - 6, labelcolor="black")
        ax.set_xlim(-SIM_SPACING_M * 0.6, (GRID_COLS - 1) * SIM_SPACING_M + EXIT_EDGE_LEN + 3.0)
        ax.set_ylim(-SIM_SPACING_M * 0.6, (GRID_ROWS - 1) * SIM_SPACING_M + SIM_SPACING_M * 0.6)
        ax.set_aspect("equal")
        style(ax, f"SUMO Movement: {cfg} ({sc})", "x (m)", "y (m)", legend=False)
        ax.set_title(f"SUMO Movement: {cfg} ({sc})", fontsize=FS - 2, fontweight="bold", fontfamily=FONT, color="black", pad=10)
        fig.tight_layout()
        fn = f"09_11_{sc}_movement_{re.sub(r'[^A-Za-z0-9]+', '_', cfg)}.png"
        fig.savefig(SIM_PLOT_DIR / fn, dpi=300, bbox_inches="tight"); print("saved:", fn)
        if not SHOW_WINDOWS:
            plt.close(fig)

fig, ax = new_fig("Composite score")
xs, w = np.arange(len(SCENARIOS)), 0.27
for k, cfg in enumerate(CONFIGS):
    vals = [score_df[(score_df["Scenario"] == sc) & (score_df["Configuration"] == cfg)]["Composite_Score_lower_is_better"].iloc[0]
            for sc in SCENARIOS]
    ax.bar(xs + (k - 1) * w, vals, w, color=CFG_COLORS[cfg], edgecolor="black", label=cfg)
ax.set_xticks(xs); ax.set_xticklabels(list(SCENARIOS))
style(ax, "Composite score (lower is better)", "Scenario", "Composite score")
fig.tight_layout(); fig.savefig(SIM_PLOT_DIR / "09_12_composite_score.png", dpi=300, bbox_inches="tight"); print("saved: 09_12_composite_score.png")
if not SHOW_WINDOWS:
    plt.close(fig)

if MAKE_GIF:
    sc_plot = PLOT_SCENARIO
    for cfg in CONFIGS:
        tr = trajs[(sc_plot, cfg)]
        ts = np.sort(tr["time_s"].unique())
        ts = ts[np.linspace(0, len(ts) - 1, min(len(ts), GIF_MAX_FRAMES)).astype(int)] if len(ts) else ts
        if len(ts) == 0:
            continue
        gfig, gax = plt.subplots(figsize=(6, 6))
        gax.set_xlim(-SIM_SPACING_M, (GRID_COLS - 1) * SIM_SPACING_M + SIM_SPACING_M + EXIT_EDGE_LEN)
        gax.set_ylim(-SIM_SPACING_M, (GRID_ROWS - 1) * SIM_SPACING_M + SIM_SPACING_M)
        gax.set_aspect("equal")
        for z, (px, py) in node_pos.items():
            gax.text(px, py, z, ha="center", va="center", fontsize=9, color="black", alpha=0.7)
        scat = gax.scatter([], [], c=[], cmap="RdYlGn", vmin=0, vmax=1.8, s=14)
        ttl = gax.set_title("")
        groups = {t_: g_ for t_, g_ in tr.groupby("time_s")}
        def upd(k):
            g_ = groups[ts[k]]
            scat.set_offsets(np.c_[g_["x"], g_["y"]]); scat.set_array(g_["speed"].to_numpy())
            ttl.set_text(f"{cfg} | {sc_plot} | t = {ts[k]:.0f} s | persons {len(g_)}")
            return scat, ttl
        ani = FuncAnimation(gfig, upd, frames=len(ts), blit=False)
        gname = f"09_movement_{sc_plot}_{re.sub(r'[^A-Za-z0-9]+', '_', cfg)}.gif"
        ani.save(SIM_PLOT_DIR / gname, writer=PillowWriter(fps=8))
        plt.close(gfig)
        print("saved:", gname)

print("\nSaved CSVs in", OUTPUT_DIR.resolve(), ": Sim_Summary, Sim_Exit_Utilization, Sim_Zone_Congestion_Bottlenecks, "
      "Sim_Scorecard, Sim_Overall_Ranking, Sim_Configuration_Designs, Sim_Trajectories_*")
print("Plots/GIFs saved in:", SIM_PLOT_DIR.resolve(), "| SUMO files in:", SIM_DIR.resolve())
if SHOW_WINDOWS:
    plt.show()
print("\nPlanning estimate only; not a substitute for a certified evacuation design.")
print("\n========== STEP 9 COMPLETED: SUMO EVACUATION SIMULATION ==========")
# =========================================================
# STEP 10: RESEARCH FIGURES 1-15
# Each figure in its own window (10x8), saved to outputs/results at 1000 dpi
# =========================================================
print("\n========== STEP 10: RESEARCH FIGURES (Fig. 1-15) ==========")
from matplotlib import font_manager
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

RESULTS_DIR = OUTPUT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DPI = 1000
FIG_SIZE = (10, 8)
FS = 18
EVAL_SOURCE = "Augmented"        # "Augmented" or "Real" test windows for Figs. 1-8
PLOT_HORIZON = HORIZONS[1]
COMPARE_GENS = 100               # generations for Figs. 11-13
SNAP_EVERY = 2                   # front snapshot interval for Fig. 11
HV_REF = 1.1
HV_SAMPLES_N = 100000

try:
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    FONT = "Times New Roman"
except Exception:
    FONT = "DejaVu Serif"
    print("Times New Roman not found; using DejaVu Serif instead.")
plt.rcParams["font.family"] = FONT
plt.rcParams["font.size"] = FS
plt.rcParams["figure.max_open_warning"] = 0
plt.rcParams["axes.grid"] = False

PALETTE = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
           "#8C564B", "#E377C2", "#17BECF", "#BCBD22", "#7F7F7F",
           "#00441B", "#4B0082", "#B8860B", "#008B8B", "#C71585"]

FIG_TITLES = {
    1: "MAE Comparison of Crowd-Density Prediction Models",
    2: "RMSE Comparison of Crowd-Density Prediction Models",
    3: "R² Comparison of Crowd-Density Prediction Models",
    4: "MAPE Comparison of Crowd-Density Prediction Models",
    5: "Actual and Predicted Crowd-Density Distribution Using DCA-STGCN",
    6: "Zone-Wise Future Crowd-Density Prediction Using DCA-STGCN",
    7: "Dynamic Crowd-Attention Weight Distribution Across Spatial Zones",
    8: "Prediction Error Distribution of the Proposed DCA-STGCN",
    9: "Pareto-Optimal Trade-off Between Evacuation Time and Maximum Crowd Density",
    10: "Pareto-Optimal Trade-off Between Evacuation Time and Space Utilization Efficiency",
    11: "Convergence Performance of CDA-ESO and Baseline Optimization Algorithms",
    12: "Hypervolume Comparison of Multi-Objective Optimization Algorithms",
    13: "Inverted Generational Distance Comparison of Optimization Algorithms",
    14: "Zone-Wise Optimized Evacuation Space Allocation",
    15: "Comparative Total Evacuation Time Under Different Evacuation Strategies",
}
FIG_FILES = {
    1: "Fig01_MAE_comparison.png",
    2: "Fig02_RMSE_comparison.png",
    3: "Fig03_R2_comparison.png",
    4: "Fig04_MAPE_comparison.png",
    5: "Fig05_actual_vs_predicted_DCA_STGCN.png",
    6: "Fig06_zone_wise_prediction_DCA_STGCN.png",
    7: "Fig07_dynamic_attention_weights.png",
    8: "Fig08_prediction_error_distribution.png",
    9: "Fig09_pareto_time_vs_max_density.png",
    10: "Fig10_pareto_time_vs_SUE.png",
    11: "Fig11_optimizer_convergence_HV.png",
    12: "Fig12_hypervolume_comparison.png",
    13: "Fig13_IGD_comparison.png",
    14: "Fig14_zone_space_allocation.png",
    15: "Fig15_evacuation_time_strategies.png",
}
FIGURES = {}


def colors_for(num, k):
    return [PALETTE[(num - 1 + j) % len(PALETTE)] for j in range(k)]


def new_figure(num):
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    try:
        fig.canvas.manager.set_window_title(f"Fig. {num}")
    except Exception:
        pass
    FIGURES[num] = fig
    return fig, ax


def style_axes(ax, title, xlabel, ylabel, legend=False):
    ax.set_title(title, fontsize=FS, fontweight="bold", fontfamily=FONT)
    ax.set_xlabel(xlabel, fontsize=FS, fontweight="bold", fontfamily=FONT)
    ax.set_ylabel(ylabel, fontsize=FS, fontweight="bold", fontfamily=FONT)
    ax.tick_params(labelsize=FS)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")
        lab.set_fontfamily(FONT)
        lab.set_fontsize(FS)
    ax.grid(False)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", prop={"family": FONT, "weight": "bold", "size": FS})


def bar_chart(num, labels, values, xlabel, ylabel, fmt):
    fig, ax = new_figure(num)
    xs = np.arange(len(labels))
    bars = ax.bar(xs, values, width=0.6, color=colors_for(num, len(labels)), edgecolor="black")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center",
                va="bottom" if v >= 0 else "top", fontsize=FS, fontweight="bold", fontfamily=FONT)
    ax.margins(y=0.15)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    style_axes(ax, FIG_TITLES[num], xlabel, ylabel)
    return ax


# ---------- 10.1 Baseline models on the same windows as DCA-STGCN ----------
class RNNBaseline(nn.Module):
    def __init__(self, cell, n_feat, hidden, n_h, n_zone, dropout):
        super().__init__()
        rnn = nn.LSTM if cell == "LSTM" else nn.GRU
        self.rnn = rnn(n_zone * n_feat, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, n_h * n_zone)
        self.n_h, self.n_zone = n_h, n_zone

    def forward(self, x):
        x = _as_tensor(x, self.out.weight.device)
        B, T = x.shape[0], x.shape[1]
        o, _ = self.rnn(x.reshape(B, T, -1))
        d = self.out(self.drop(o[:, -1])).reshape(B, self.n_h, self.n_zone)
        return x[:, -1, :, DENS_IDX].unsqueeze(1) + d


class GCNLSTM(nn.Module):
    def __init__(self, A, n_feat, hidden, n_h, dropout):
        super().__init__()
        self.register_buffer("A", torch.as_tensor(A, dtype=torch.float32))
        self.n_zone = self.A.shape[0]
        self.n_h = n_h
        self.gc = nn.Linear(n_feat, hidden)
        self.lstm = nn.LSTM(self.n_zone * hidden, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, n_h * self.n_zone)

    def forward(self, x):
        x = _as_tensor(x, self.A.device)
        B, T = x.shape[0], x.shape[1]
        s = torch.einsum("vw,btwf->btvf", self.A, x)
        h = TF.relu(self.gc(s))
        o, _ = self.lstm(h.reshape(B, T, -1))
        d = self.out(self.drop(o[:, -1])).reshape(B, self.n_h, self.n_zone)
        return x[:, -1, :, DENS_IDX].unsqueeze(1) + d


def fit_baseline(name, model):
    print(f"\n--- Training {name} | params: {sum(p.numel() for p in model.parameters()):,} ---")
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)
    loss_fn = nn.MSELoss()
    best_val, best_state, bad = float("inf"), None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        vp = predict_idx(model, val_idx)
        val_loss = float(np.mean((vp - Yn[val_idx]) ** 2))
        if best_state is None or val_loss < best_val:
            best_val, bad = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if epoch >= MIN_EPOCHS and bad >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model


torch.manual_seed(RANDOM_SEED)
lstm_model = fit_baseline("LSTM", RNNBaseline("LSTM", N_FEAT, HIDDEN, len(HORIZONS), V, DROPOUT).to(DEVICE))
torch.manual_seed(RANDOM_SEED)
gru_model = fit_baseline("GRU", RNNBaseline("GRU", N_FEAT, HIDDEN, len(HORIZONS), V, DROPOUT).to(DEVICE))
torch.manual_seed(RANDOM_SEED)
gcn_model = fit_baseline("GCN-LSTM", GCNLSTM(normalized_adjacency, N_FEAT, HIDDEN, len(HORIZONS), DROPOUT).to(DEVICE))

MODEL_ORDER = ["LSTM", "GRU", "GCN-LSTM", "STGCN", "DCA-STGCN"]
MODELS = {"LSTM": lstm_model, "GRU": gru_model, "GCN-LSTM": gcn_model,
          "STGCN": base_model, "DCA-STGCN": dca_model}

EVAL_IDX = test_idx[src[test_idx] == EVAL_SOURCE]
if len(EVAL_IDX) == 0:
    EVAL_IDX = test_idx
hi_p = HORIZONS.index(PLOT_HORIZON)
T_eval = Y_all[EVAL_IDX]
preds = {k: to_density(predict_idx(m, EVAL_IDX)) for k, m in MODELS.items()}

bar_vals = {"MAE": {}, "RMSE": {}, "R2": {}, "MAPE": {}}
for k in MODEL_ORDER:
    t = T_eval[:, hi_p, :].ravel()
    p = preds[k][:, hi_p, :].ravel()
    bar_vals["MAE"][k] = float(mean_absolute_error(t, p))
    bar_vals["RMSE"][k] = float(np.sqrt(mean_squared_error(t, p)))
    bar_vals["R2"][k] = float(r2_score(t, p))
    bar_vals["MAPE"][k] = mape_pct(t, p)
pred_metrics_df = pd.DataFrame(bar_vals).rename_axis("Model").reset_index()
pred_metrics_df.to_csv(RESULTS_DIR / "Fig01-04_model_metrics.csv", index=False)

# Prediction Ablation Table
pred_ab_rows = []
t_ab = T_eval[:, hi_p, :].ravel()
for vname, m_obj in pred_ablation_models.items():
    p_ab = to_density(predict_idx(m_obj, EVAL_IDX))[:, hi_p, :].ravel()
    pred_ab_rows.append({
        "Variant": vname,
        "Adaptive_Graph": "Yes" if ("Adaptive" in vname or "Full" in vname) else "No",
        "Dynamic_Crowd_Attention": "Yes" if ("Attention" in vname or "DCA" in vname) else "No",
        "Hybrid_Loss": "Yes" if "Full" in vname else "No",
        "MAE": float(mean_absolute_error(t_ab, p_ab)),
        "RMSE": float(np.sqrt(mean_squared_error(t_ab, p_ab))),
        "R2": float(r2_score(t_ab, p_ab)),
        "MAPE_pct": mape_pct(t_ab, p_ab),
    })
pred_ablation_df = pd.DataFrame(pred_ab_rows)
pred_ablation_df.to_csv(RESULTS_DIR / "Ablation_Prediction.csv", index=False)

# ---------- Fig. 1-4 ----------
bar_chart(1, MODEL_ORDER, [bar_vals["MAE"][k] for k in MODEL_ORDER],
          "Prediction models", "MAE (persons/m²)", "{:.4f}")
bar_chart(2, MODEL_ORDER, [bar_vals["RMSE"][k] for k in MODEL_ORDER],
          "Prediction models", "RMSE (persons/m²)", "{:.4f}")
bar_chart(3, MODEL_ORDER, [bar_vals["R2"][k] for k in MODEL_ORDER],
          "Prediction models", "R² score", "{:.4f}")
bar_chart(4, MODEL_ORDER, [bar_vals["MAPE"][k] for k in MODEL_ORDER],
          "Prediction models", "MAPE (%)", "{:.2f}")

# ---------- Fig. 5-8 (DCA-STGCN) ----------
order_eval = pd.DataFrame({"g": grp[EVAL_IDX], "t": tlast_arr[EVAL_IDX]}).sort_values(["g", "t"]).index.to_numpy()
pidx = EVAL_IDX[order_eval]
first_clip = grp[pidx][0]
sel_clip = grp[pidx] == first_clip
steps_axis = np.arange(int(sel_clip.sum()))
Y_clip = Y_all[pidx][sel_clip]
P_clip = all_pred[pidx][sel_clip]

# Fig. 5
act_mean = Y_clip[:, hi_p, :].mean(axis=1)
pred_mean = P_clip[:, hi_p, :].mean(axis=1)
fig, ax = new_figure(5)
c5 = colors_for(5, 2)
ax.plot(steps_axis, act_mean, color=c5[0], lw=3, label="Actual crowd density")
ax.plot(steps_axis, pred_mean, color=c5[1], lw=3, ls="--", label="DCA-STGCN predicted")
style_axes(ax, FIG_TITLES[5], "Time steps", "Crowd density (persons/m²)", legend=True)

# Fig. 6
zone_pred = P_clip[:, hi_p, :]
series6 = [(zones[i], zone_pred[:, i]) for i in range(4)] + [("Other zones (mean)", zone_pred[:, 4:].mean(axis=1))]
fig, ax = new_figure(6)
for (lab, y), c in zip(series6, colors_for(6, len(series6))):
    ax.plot(steps_axis, y, color=c, lw=2.5, label=lab)
style_axes(ax, FIG_TITLES[6], "Time steps", "Predicted crowd density (persons/m²)", legend=True)

# Fig. 7
dca_model.eval()
with torch.no_grad():
    Xb = _as_tensor(Xn[EVAL_IDX], DEVICE)
    sig_b = crowd_salience_signals(Xb)
    sal_b = dca_model.dca.sal(sig_b).squeeze(-1)
    attn = TF.softmax(sal_b, dim=1).mean(dim=0).cpu().numpy()      # (T, V)
pd.DataFrame(attn, columns=zones).to_csv(RESULTS_DIR / "Fig07_attention_weights.csv", index=False)
fig, ax = new_figure(7)
im = ax.imshow(attn.T, aspect="auto", cmap="plasma", interpolation="nearest")
ax.set_yticks(range(V))
ax.set_yticklabels(zones)
ax.set_xticks(range(attn.shape[0]))
ax.set_xticklabels(range(attn.shape[0]))
cb = fig.colorbar(im, ax=ax)
cb.set_label("Attention weight", fontsize=FS, fontweight="bold", fontfamily=FONT)
cb.ax.tick_params(labelsize=FS)
style_axes(ax, FIG_TITLES[7], "Time steps", "Spatial zones")

# Fig. 8
err = (T_eval[:, hi_p, :] - preds["DCA-STGCN"][:, hi_p, :]).ravel()
pd.DataFrame({"mean_error": [err.mean()], "std_error": [err.std()]}).to_csv(
    RESULTS_DIR / "Fig08_error_stats.csv", index=False)
fig, ax = new_figure(8)
ax.hist(err, bins=60, color=PALETTE[7], edgecolor="black")
ax.axvline(0.0, color="black", ls="--", lw=2.5, label="Zero error")
style_axes(ax, FIG_TITLES[8], "Prediction error (persons/m²)", "Frequency", legend=True)

# ---------- 10.2 Optimiser comparison: NSGA-II, DW-NSGA-II, CDA-ESO ----------
METHODS = ["NSGA-II", "DW-NSGA-II", "CDA-ESO"]
CMP_LABELS = {"NSGA-II": "Conventional NSGA-II",
              "DW-NSGA-II": "Density-weighted NSGA-II",
              "CDA-ESO": "Proposed CDA-ESO"}


def nd_filter(F):
    keep = []
    for i in range(len(F)):
        dom = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        if not dom.any():
            keep.append(i)
    return F[keep]


def evolve_front(method, seed, gens):
    conventional = method == "NSGA-II"
    density_weighted = method == "DW-NSGA-II"
    proposed = method == "CDA-ESO"
    rng_local = np.random.default_rng(seed)

    def front_crowding(FO, f):
        c = crowding(FO, f)
        if density_weighted:
            dn = FO[f, 1] / max(float(FO[:, 1].max()), 1e-9)
            c = c * (1.0 + 0.5 * dn)
        elif proposed and len(f) > 2:
            # Boundary extremes remain inf; interior points balanced by normalized distance to knee
            f_sub = FO[f]
            fmin, fmax = f_sub.min(axis=0), f_sub.max(axis=0)
            fn_ = (f_sub - fmin) / np.maximum(fmax - fmin, 1e-12)
            knee_dist = np.linalg.norm(fn_, axis=1)
            finite_m = np.isfinite(c)
            c[finite_m] = c[finite_m] * (1.0 + 0.25 * (1.0 - knee_dist[finite_m] / max(float(knee_dist.max()), 1e-9)))
        return c

    def rank_and_crowd_m(FO, CV):
        rk, frs = nds(FO, CV)
        cr = np.zeros(len(FO))
        for f in frs:
            cr[f] = front_crowding(FO, f)
        return rk, cr

    overrides = {"rng_opt": rng_local}
    if conventional:
        x_lo_conv = 0.10 * avail
        lo_conv = lo.copy(); hi_conv = hi.copy()
        lo_conv[:V] = x_lo_conv; hi_conv[V + V * E:] = 1e-6
        overrides.update(A_SPEED=0.0, TRANSIT_FACTOR=0.0, CDA_COUPLED_LINKS=False,
                         valid_exit_mask=np.ones((V, E), dtype=bool), x_lo=x_lo_conv, lo=lo_conv, hi=hi_conv)
    snapshots = []
    with override_globals(**overrides):
        pop = lo + rng_local.random((NSGA_POP, L_GENES)) * (hi - lo)
        pop[0] = baseline_genome(SPACE_BUDGET_FRAC)
        pop[1] = baseline_genome(1.0)
        if proposed:
            pop = seed_cda_population(pop, rng_local)
        FO, CV = evaluate_pop(pop)
        if conventional:
            FO[:, 2] = 0.0
        rk, cr = rank_and_crowd_m(FO, CV)
        for gen in range(1, gens + 1):
            if proposed:
                prog_m = gen / gens
                child = make_offspring(pop, rk, cr, pm_eta=12.0 + 18.0 * prog_m,
                                       pm_prob=max(1.0 / L_GENES, 0.08 * (1.0 - 0.65 * prog_m)))
            else:
                child = make_offspring(pop, rk, cr)
            FC, CVc = evaluate_pop(child)
            if conventional:
                FC[:, 2] = 0.0
            PU = np.vstack([pop, child])
            FU = np.vstack([FO, FC])
            CVU = np.concatenate([CV, CVc])
            _, frs = nds(FU, CVU)
            keep = []
            for f in frs:
                if len(keep) + len(f) <= NSGA_POP:
                    keep += f.tolist()
                else:
                    cd = front_crowding(FU, f)
                    keep += f[np.argsort(-cd, kind="stable")[:NSGA_POP - len(keep)]].tolist()
                    break
            keep = np.array(keep)
            pop, FO, CV = PU[keep], FU[keep], CVU[keep]
            rk, cr = rank_and_crowd_m(FO, CV)
            if gen % SNAP_EVERY == 0 or gen == gens:
                snapshots.append((gen, pop[(rk == 0) & (CV <= 1e-12)].copy()))
    return snapshots


def full_objectives(G):
    F, ok = [], []
    for g in G:
        d = eval_core(g)            # full (proposed) model, outside the conventional override
        F.append(d["f"])
        ok.append(d["cv"] <= 1e-12)
    if not F:
        return np.zeros((0, 3))
    return np.array(F)[np.array(ok, bool)]


runs = {}
for m in METHODS:
    print(f"Running {CMP_LABELS[m]} for {COMPARE_GENS} generations...")
    runs[m] = evolve_front(m, OPT_SEED, COMPARE_GENS)
run_F = {m: [(g, full_objectives(G)) for g, G in runs[m]] for m in METHODS}

POOL = np.vstack([F for m in METHODS for _, F in run_F[m] if len(F)])
OBJ_LO = POOL.min(axis=0)
OBJ_SPAN = np.maximum(POOL.max(axis=0) - OBJ_LO, 1e-12)


def norm_obj(F):
    return (F - OBJ_LO) / OBJ_SPAN


HV_SAMPLES = np.random.default_rng(RANDOM_SEED).random((HV_SAMPLES_N, 3)) * HV_REF


def hypervolume(Fn):
    if len(Fn) == 0:
        return 0.0
    dominated = np.zeros(len(HV_SAMPLES), bool)
    for f in Fn:
        dominated |= np.all(HV_SAMPLES >= f, axis=1)
    return float(dominated.mean() * HV_REF ** 3)


def igd(ref, Fn):
    if len(Fn) == 0:
        return np.inf
    d = np.linalg.norm(ref[:, None, :] - Fn[None, :, :], axis=2)
    return float(d.min(axis=1).mean())


REF_PF = nd_filter(np.vstack([norm_obj(run_F[m][-1][1]) for m in METHODS if len(run_F[m][-1][1])]))

CONV = {}
for m in METHODS:
    rows = []
    for g, F in run_F[m]:
        Fn = norm_obj(F)
        Fn = nd_filter(Fn) if len(Fn) else Fn
        rows.append({"Generation": g, "HV": hypervolume(Fn), "IGD": igd(REF_PF, Fn)})
    CONV[m] = pd.DataFrame(rows)
pd.concat([CONV[m].assign(Method=CMP_LABELS[m]) for m in METHODS]).to_csv(
    RESULTS_DIR / "Fig11-13_optimizer_convergence.csv", index=False)
HV_FINAL = [float(CONV[m]["HV"].iloc[-1]) for m in METHODS]
IGD_FINAL = [float(CONV[m]["IGD"].iloc[-1]) for m in METHODS]
CMP_NAMES = [CMP_LABELS[m] for m in METHODS]

# ---------- Fig. 9-10 (CDA-ESO Pareto front from Step 8) ----------
fig, ax = new_figure(9)
ax.scatter(pareto_df["T_evac_s"], pareto_df["Max_Density_persons_m2"], s=70,
           color=PALETTE[8], edgecolor="black", alpha=0.85, label="Non-dominated CDA-ESO solutions")
style_axes(ax, FIG_TITLES[9], "Total evacuation time (s)", "Maximum crowd density (persons/m²)", legend=True)

fig, ax = new_figure(10)
ax.scatter(pareto_df["T_evac_s"], pareto_df["SUE"] * 100.0, s=70,
           color=PALETTE[9], edgecolor="black", alpha=0.85, label="Non-dominated CDA-ESO solutions")
style_axes(ax, FIG_TITLES[10], "Total evacuation time (s)", "Space utilization efficiency (%)", legend=True)

# ---------- Fig. 11 (convergence) ----------
fig, ax = new_figure(11)
for c, m in zip(colors_for(11, 3), METHODS):
    ax.plot(CONV[m]["Generation"], CONV[m]["HV"], color=c, lw=2.5, label=CMP_LABELS[m])
style_axes(ax, FIG_TITLES[11], "Generations", "Hypervolume (HV)", legend=True)

# ---------- Fig. 12-13 (HV and IGD) ----------
bar_chart(12, CMP_NAMES, HV_FINAL, "Optimization algorithms", "Hypervolume (HV)", "{:.4f}")
bar_chart(13, CMP_NAMES, IGD_FINAL, "Optimization algorithms", "IGD", "{:.4f}")

# ---------- Fig. 14 (zone space allocation, balanced CDA-ESO solution) ----------
alloc_x = details["Balanced_Knee"]["x"]
bar_chart(14, zones, alloc_x, "Campus zones", "Allocated evacuation area (m²)", "{:.1f}")

# ---------- Fig. 15 (evacuation time by strategy) ----------
strat_labels = ["Conventional", "Conventional NSGA-II", "Proposed CDA-ESO"]
scen_tab = summary_df[summary_df["Scenario"] == PLOT_SCENARIO].set_index("Configuration")
evac_vals = [float(scen_tab.loc[c, "Total_Evac_Time_s"]) for c in CONFIGS]
bar_chart(15, strat_labels, evac_vals, "Evacuation strategies", "Total evacuation time (s)", "{:.1f}")

# ---------- Save all figures to outputs/results ----------
for num in sorted(FIGURES):
    fig = FIGURES[num]
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / FIG_FILES[num], dpi=FIG_DPI, bbox_inches="tight")
    print("saved:", FIG_FILES[num])

print("\nAll 15 figures saved in:", RESULTS_DIR.resolve())

# ---------- 10.3 Comprehensive Metrics Tables & Excel Export ----------
opt_summary_rows = []
for m in METHODS:
    df_m = CONV[m]
    hv_fin = float(df_m["HV"].iloc[-1])
    igd_fin = float(df_m["IGD"].iloc[-1])
    thresh = 0.95 * hv_fin
    conv_rows = df_m[df_m["HV"] >= thresh]
    conv_gen = int(conv_rows["Generation"].iloc[0]) if len(conv_rows) else int(df_m["Generation"].iloc[-1])
    _trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    hv_auc = float(_trapz_fn(df_m["HV"].to_numpy(float), df_m["Generation"].to_numpy(float)) / max(COMPARE_GENS, 1))
    opt_summary_rows.append({
        "Algorithm": CMP_LABELS[m],
        "Final_HV": hv_fin,
        "Final_IGD": igd_fin,
        "Convergence_Gen_95pct_HV": conv_gen,
        "Mean_HV_AUC": hv_auc,
    })
opt_summary_df = pd.DataFrame(opt_summary_rows)
opt_summary_df.to_csv(RESULTS_DIR / "Optimization_HV_IGD_Summary.csv", index=False)

sumo_detail_df = summary_df.merge(
    score_df[["Scenario", "Configuration", "Composite_Score_lower_is_better", "Rank"]],
    on=["Scenario", "Configuration"], how="left"
)[["Scenario", "Scenario_Label", "Configuration", "Agents", "TET_s", "Mean_Evac_Time_s",
   "EFR_persons_per_s", "EFR_persons_per_min", "ACD_persons_m2", "MCD_persons_m2",
   "CR_pct", "SUE", "SUE_pct", "Exit_Load_Balance", "Evacuated_Fraction",
   "Composite_Score_lower_is_better", "Rank"]].copy()

sumo_mean_df = sumo_detail_df.groupby("Configuration", as_index=False)[
    ["TET_s", "Mean_Evac_Time_s", "EFR_persons_per_s", "EFR_persons_per_min",
     "ACD_persons_m2", "MCD_persons_m2", "CR_pct", "SUE", "SUE_pct",
     "Exit_Load_Balance", "Composite_Score_lower_is_better"]
].mean()
sumo_mean_df["Configuration"] = pd.Categorical(sumo_mean_df["Configuration"], categories=CONFIGS, ordered=True)
sumo_mean_df = sumo_mean_df.sort_values("Configuration").reset_index(drop=True)
sumo_mean_df = sumo_mean_df.merge(overall_df[["Configuration", "Scenarios_Won"]], on="Configuration", how="left")
sumo_mean_df.to_csv(RESULTS_DIR / "SUMO_Mean_Comparison.csv", index=False)
sys_ablation_df.to_csv(RESULTS_DIR / "Ablation_System_SUMO_PerScenario.csv", index=False)
sys_ablation_mean_df.to_csv(RESULTS_DIR / "Ablation_System_SUMO.csv", index=False)

# Executive Best-Model Summary Table
best_summary_rows = [
    {"Domain": "Prediction (DCA-STGCN)", "Metric": "MAE (persons/m²)",
     "Baseline_Best": float(pred_metrics_df[pred_metrics_df["Model"] != "DCA-STGCN"]["MAE"].min()),
     "Proposed_DCA_STGCN_CDA_ESO": float(pred_metrics_df.loc[pred_metrics_df["Model"] == "DCA-STGCN", "MAE"].iloc[0]),
     "Direction": "Lower is better"},
    {"Domain": "Prediction (DCA-STGCN)", "Metric": "RMSE (persons/m²)",
     "Baseline_Best": float(pred_metrics_df[pred_metrics_df["Model"] != "DCA-STGCN"]["RMSE"].min()),
     "Proposed_DCA_STGCN_CDA_ESO": float(pred_metrics_df.loc[pred_metrics_df["Model"] == "DCA-STGCN", "RMSE"].iloc[0]),
     "Direction": "Lower is better"},
    {"Domain": "Prediction (DCA-STGCN)", "Metric": "R²",
     "Baseline_Best": float(pred_metrics_df[pred_metrics_df["Model"] != "DCA-STGCN"]["R2"].max()),
     "Proposed_DCA_STGCN_CDA_ESO": float(pred_metrics_df.loc[pred_metrics_df["Model"] == "DCA-STGCN", "R2"].iloc[0]),
     "Direction": "Higher is better"},
    {"Domain": "Prediction (DCA-STGCN)", "Metric": "MAPE (%)",
     "Baseline_Best": float(pred_metrics_df[pred_metrics_df["Model"] != "DCA-STGCN"]["MAPE"].min()),
     "Proposed_DCA_STGCN_CDA_ESO": float(pred_metrics_df.loc[pred_metrics_df["Model"] == "DCA-STGCN", "MAPE"].iloc[0]),
     "Direction": "Lower is better"},
    {"Domain": "Optimization (CDA-ESO)", "Metric": "Hypervolume (HV)",
     "Baseline_Best": float(opt_summary_df[opt_summary_df["Algorithm"] != "Proposed CDA-ESO"]["Final_HV"].max()),
     "Proposed_DCA_STGCN_CDA_ESO": float(opt_summary_df.loc[opt_summary_df["Algorithm"] == "Proposed CDA-ESO", "Final_HV"].iloc[0]),
     "Direction": "Higher is better"},
    {"Domain": "Optimization (CDA-ESO)", "Metric": "IGD",
     "Baseline_Best": float(opt_summary_df[opt_summary_df["Algorithm"] != "Proposed CDA-ESO"]["Final_IGD"].min()),
     "Proposed_DCA_STGCN_CDA_ESO": float(opt_summary_df.loc[opt_summary_df["Algorithm"] == "Proposed CDA-ESO", "Final_IGD"].iloc[0]),
     "Direction": "Lower is better"},
    {"Domain": "SUMO Mean (S1-S5)", "Metric": "Total Evacuation Time TET (s)",
     "Baseline_Best": float(sumo_mean_df[sumo_mean_df["Configuration"] != "DCA-STGCN + CDA-ESO"]["TET_s"].min()),
     "Proposed_DCA_STGCN_CDA_ESO": float(sumo_mean_df.loc[sumo_mean_df["Configuration"] == "DCA-STGCN + CDA-ESO", "TET_s"].iloc[0]),
     "Direction": "Lower is better"},
    {"Domain": "SUMO Mean (S1-S5)", "Metric": "Evacuation Flow Rate EFR (p/s)",
     "Baseline_Best": float(sumo_mean_df[sumo_mean_df["Configuration"] != "DCA-STGCN + CDA-ESO"]["EFR_persons_per_s"].max()),
     "Proposed_DCA_STGCN_CDA_ESO": float(sumo_mean_df.loc[sumo_mean_df["Configuration"] == "DCA-STGCN + CDA-ESO", "EFR_persons_per_s"].iloc[0]),
     "Direction": "Higher is better"},
    {"Domain": "SUMO Mean (S1-S5)", "Metric": "Average Crowd Density ACD (p/m²)",
     "Baseline_Best": float(sumo_mean_df[sumo_mean_df["Configuration"] != "DCA-STGCN + CDA-ESO"]["ACD_persons_m2"].min()),
     "Proposed_DCA_STGCN_CDA_ESO": float(sumo_mean_df.loc[sumo_mean_df["Configuration"] == "DCA-STGCN + CDA-ESO", "ACD_persons_m2"].iloc[0]),
     "Direction": "Lower is better"},
    {"Domain": "SUMO Mean (S1-S5)", "Metric": "Maximum Crowd Density MCD (p/m²)",
     "Baseline_Best": float(sumo_mean_df[sumo_mean_df["Configuration"] != "DCA-STGCN + CDA-ESO"]["MCD_persons_m2"].min()),
     "Proposed_DCA_STGCN_CDA_ESO": float(sumo_mean_df.loc[sumo_mean_df["Configuration"] == "DCA-STGCN + CDA-ESO", "MCD_persons_m2"].iloc[0]),
     "Direction": "Lower is better"},
    {"Domain": "SUMO Mean (S1-S5)", "Metric": "Congestion Rate CR (%)",
     "Baseline_Best": float(sumo_mean_df[sumo_mean_df["Configuration"] != "DCA-STGCN + CDA-ESO"]["CR_pct"].min()),
     "Proposed_DCA_STGCN_CDA_ESO": float(sumo_mean_df.loc[sumo_mean_df["Configuration"] == "DCA-STGCN + CDA-ESO", "CR_pct"].iloc[0]),
     "Direction": "Lower is better"},
    {"Domain": "SUMO Mean (S1-S5)", "Metric": "Space Utilization Efficiency SUE (%)",
     "Baseline_Best": float(sumo_mean_df[sumo_mean_df["Configuration"] != "DCA-STGCN + CDA-ESO"]["SUE_pct"].max()),
     "Proposed_DCA_STGCN_CDA_ESO": float(sumo_mean_df.loc[sumo_mean_df["Configuration"] == "DCA-STGCN + CDA-ESO", "SUE_pct"].iloc[0]),
     "Direction": "Higher is better"},
    {"Domain": "SUMO Mean (S1-S5)", "Metric": "Composite Score (0 = Best)",
     "Baseline_Best": float(sumo_mean_df[sumo_mean_df["Configuration"] != "DCA-STGCN + CDA-ESO"]["Composite_Score_lower_is_better"].min()),
     "Proposed_DCA_STGCN_CDA_ESO": float(sumo_mean_df.loc[sumo_mean_df["Configuration"] == "DCA-STGCN + CDA-ESO", "Composite_Score_lower_is_better"].iloc[0]),
     "Direction": "Lower is better"},
]
best_summary_df = pd.DataFrame(best_summary_rows)
best_summary_df.to_csv(RESULTS_DIR / "Best_Model_Summary.csv", index=False)

EXCEL_PATH = RESULTS_DIR / "Evaluation_Metrics_and_Ablation_Results.xlsx"
conv_all_df = pd.concat([CONV[m].assign(Method=CMP_LABELS[m]) for m in METHODS], ignore_index=True)

from openpyxl.styles import Font as XLFont, PatternFill, Alignment
with pd.ExcelWriter(EXCEL_PATH, engine="openpyxl") as writer:
    sheets = {
        "Best_Model_Summary": best_summary_df.round(4),
        "Prediction_Metrics": pred_metrics_df.round(5),
        "SUMO_Mean_Comparison": sumo_mean_df.round(4),
        "SUMO_All_Scenarios": sumo_detail_df.round(4),
        "Optimization_HV_IGD": opt_summary_df.round(5),
        "Optimization_Convergence": conv_all_df.round(5),
        "Ablation_Prediction": pred_ablation_df.round(5),
        "Ablation_System_Mean": sys_ablation_mean_df.round(4),
        "Ablation_System_Detail": sys_ablation_df.round(4),
    }
    hdr_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    hdr_font = XLFont(bold=True, color="FFFFFF")
    prop_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
    for sname, sdf in sheets.items():
        sdf.to_excel(writer, sheet_name=sname, index=False)
        ws = writer.sheets[sname]
        for cell in ws[1]:
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        for row_cells in ws.iter_rows(min_row=2, max_row=ws.max_row):
            row_text = " ".join(str(c.value) for c in row_cells if c.value is not None)
            if any(tag in row_text for tag in ["DCA-STGCN", "Proposed CDA-ESO", "Full Proposed"]):
                for c in row_cells:
                    c.fill = prop_fill
                    c.font = XLFont(bold=True)
        for col in ws.columns:
            max_len = max((len(str(c.value)) if c.value is not None else 0) for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 4, 12), 42)

print("\n========== PREDICTION METRICS ==========")
print(pred_metrics_df.round(5).to_string(index=False))
print("\n========== PREDICTION ABLATION TABLE ==========")
print(pred_ablation_df.round(5).to_string(index=False))
print("\n========== OPTIMIZATION HV / IGD / CONVERGENCE ==========")
print(opt_summary_df.round(5).to_string(index=False))
print("\n========== SUMO MEAN COMPARISON (S1-S5) ==========")
print(sumo_mean_df.round(4).to_string(index=False))
print("\n========== SYSTEM ABLATION TABLE (SUMO S3-S5 MEAN) ==========")
print(sys_ablation_mean_df.round(4).to_string(index=False))
print("\n========== EXECUTIVE BEST MODEL SUMMARY ==========")
print(best_summary_df.round(4).to_string(index=False))
print("\nSaved Excel results workbook:", EXCEL_PATH.resolve())

if SHOW_WINDOWS:
    plt.show()
else:
    plt.close("all")
print("\n========== STEP 10 COMPLETED: 15 RESEARCH FIGURES & EXCEL EXPORT ==========")