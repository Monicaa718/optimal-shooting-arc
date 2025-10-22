import pandas as pd
import numpy as np
import os

def find_shot_times(ball_df, shot_time, rim_height=10.0, window=3.0, tol=0.3):
    """
    release_time: shot_time
    peak_time: maximum height in window
    end_time: first time after peak when radius within [rim_height - tol, rim_height + tol]
    """
    release_time = shot_time

    # limit the time window（±window in second）
    near_shot = ball_df[
        (ball_df["game_clock"] >= shot_time - window) & 
        (ball_df["game_clock"] <= shot_time + window)
    ].copy()

    # find the peak time
    idx_peak = near_shot["radius"].idxmax()
    peak_time = near_shot.loc[idx_peak, "game_clock"]

    # find the first time the ball approaching the rim height after reaching the peak
    after_peak = near_shot[near_shot["game_clock"] < peak_time].sort_values("game_clock", ascending=False)
    cross = after_peak[
        (after_peak["radius"] >= rim_height - tol) & 
        (after_peak["radius"] <= rim_height + tol)
    ]
    rim_cross_time = None
    if not cross.empty:
        rim_cross_time = cross.iloc[0]["game_clock"]  

    return release_time, peak_time, rim_cross_time


def segment_all_shots(jump_shots, converted_dir, out_csv, rim_height=10.0, tol=0.3):
    """
    look through all of the jump shots and find release_time, peak_time, rim_cross_time(the first time approaching 10ft)
    """
    if os.path.exists(out_csv):
        segmented_df = pd.read_csv(out_csv)
        done = set(zip(segmented_df["GAME_ID"], segmented_df["SHOT_TIME"]))
        print(f"{len(done)} segments have been found，and we will find other segments.")
    else:
        segmented_df = pd.DataFrame(columns=["GAME_ID","PLAYER_ID","PLAYER_NAME","SHOT_TIME","PEAK_TIME","END_TIME"])
        done = set()

    for i, shot in jump_shots.iterrows():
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
            release, peak, rim_cross = find_shot_times(ball_df, shot_time, rim_height=rim_height, tol=tol)

            segmented_df = pd.DataFrame([{
                "GAME_ID": game_id,
                "PLAYER_ID": shot["PLAYER_ID"],
                "PLAYER_NAME": shot["PLAYER_NAME"],
                "SHOT_TIME": release,
                "PEAK_TIME": peak,
                "END_TIME": rim_cross
            }])

            segmented_df.to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)

        except Exception as e:
            print(f"Error processing {game_id} shot {shot_time}: {e}")
            continue

    print("segmentation is done!")

if __name__ == "__main__":
    jump_shots = pd.read_csv("jump_shots.csv")
    segment_all_shots(
        jump_shots,
        converted_dir="data/converted",
        out_csv="jump_shot_segments_updated.csv",
        rim_height=10.0
    )

