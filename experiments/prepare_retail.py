"""Online Retail 원본 xlsx를 스트리밍용 CSV로 1회 변환한다."""

import sys

import pandas as pd


def main(src, dst):
    df = pd.read_excel(src, dtype=str)
    df = df.fillna("")
    df.to_csv(dst, index=False)
    print(f"{len(df):,} rows -> {dst}")
    print(list(df.columns))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
