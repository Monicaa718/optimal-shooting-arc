import pandas as pd
import numpy as np
import os

g = 32.17  # ft/s^2

def find_shot_times(ball_df, shot_time, rim_height=10.0, window=3.0, tol=0.3):
    """
    release_time: shot_time
    peak_time: maximum height in window
    end_time: first time after peak when radius enters rim_height ± tol
    pred_end_time: physics-based predicted rim crossing (prof. Scott)
    """
    release_time = shot_time

    # limit the window around the shot
    near_shot = ball_df[
        (ball_df["game_clock"] >= shot_time - window) & 
        (ball_df["game_clock"] <= shot_time + window)
    ].copy()

    # -----------------------------
    # 1. Find peak
    # -----------------------------
    if near_shot.empty:
        return release_time, np.nan, np.nan, np.nan

    idx_peak = near_shot["radius"].idxmax()
    peak_time = near_shot.loc[idx_peak, "game_clock"]
    h_peak = near_shot.loc[idx_peak, "radius"]

    # -----------------------------
    # 2. Physics-based predicted end time
    # -----------------------------
    pred_end_time = np.nan
    if h_peak > rim_height:
        dt = np.sqrt(2 * (h_peak - rim_height) / g)
        pred_end_time = peak_time - dt  # clock counts down

    # -----------------------------
    # 3. Data-based actual rim crossing (your old rule)
    # -----------------------------
    after_peak = near_shot[near_shot["game_clock"] < peak_time].sort_values("game_clock", ascending=False)

    cross = after_peak[
        (after_peak["radius"] >= rim_height - tol) & 
        (after_peak["radius"] <= rim_height + tol)
    ]

    rim_cross_time = np.nan
    if not cross.empty:
        rim_cross_time = cross.iloc[0]["game_clock"]

    return release_time, peak_time, rim_cross_time, pred_end_time


def segment_all_shots(jump_shots, converted_dir, out_csv, rim_height=10.0, tol=0.3):
    """
    Produces columns:
    GAME_ID, PLAYER_ID, PLAYER_NAME, SHOT_TIME, PEAK_TIME, END_TIME, PRED_END_TIME
    """
    columns = ["GAME_ID","PLAYER_ID","PLAYER_NAME","SHOT_TIME","PEAK_TIME","END_TIME","PRED_END_TIME"]

    if os.path.exists(out_csv):
        segmented_df = pd.read_csv(out_csv)
        done = set(zip(segmented_df["GAME_ID"], segmented_df["SHOT_TIME"]))
        print(f"{len(done)} segments already found.")
    else:
        segmented_df = pd.DataFrame(columns=columns)
        done = set()

    for _, shot in jump_shots.iterrows():
        game_id = str(shot["GAME_ID"]).zfill(10)
        shot_time = shot["SHOT_TIME"]

        if (game_id, shot_time) in done:
            continue

        path = os.path.join(converted_dir, f"{game_id}_converted.csv")
        if not os.path.exists(path):
            continue

        try:
            df = pd.read_csv(path)
            ball_df = df[(df["player_id"] == -1) & (df["quarter"] == shot["PERIOD"])]

            release, peak, rim_cross, pred_end = find_shot_times(
                ball_df, shot_time, rim_height=rim_height, tol=tol
            )

            row = {
                "GAME_ID": game_id,
                "PLAYER_ID": shot["PLAYER_ID"],
                "PLAYER_NAME": shot["PLAYER_NAME"],
                "SHOT_TIME": release,
                "PEAK_TIME": peak,
                "END_TIME": rim_cross,
                "PRED_END_TIME": pred_end
            }

            pd.DataFrame([row]).to_csv(
                out_csv, mode="a", header=not os.path.exists(out_csv), index=False
            )

        except Exception as e:
            print(f"Error processing {game_id} shot {shot_time}: {e}")
            continue

    print("Segmentation done.")

if __name__ == "__main__":
    jump_shots = pd.read_csv("jump_shots.csv")
    segment_all_shots(
        jump_shots,
        converted_dir="data/converted",
        out_csv="jump_shot_segments_test2.csv",
        rim_height=10.0
    )