import pandas as pd
import json


def parquet_to_jsonl(parquet_file_path, jsonl_file_path):
    # ??parquet??
    df = pd.read_parquet(parquet_file_path)

    # ??????jsonl??
    with open(jsonl_file_path, "w", encoding="utf-8") as f:
        # ??DataFrame????
        for index, row in df.iterrows():
            # ???????,?????json???
            json_str = json.dumps(row.to_dict(), ensure_ascii=False)
            # ???jsonl???
            f.write(json_str + "\n")


if __name__ == "__main__":
    parquet_to_jsonl("./train.parquet", "./fim_singline.jsonl")
