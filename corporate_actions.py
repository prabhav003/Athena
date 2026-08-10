import os
import re


# Folder containing the downloaded CSV files
FOLDER = "data/corporate_actions"


def extract_ticker(filename):
    """
    Extract ticker from:
    
    CF-CA-equities-ADANIENT-08-08-2011-to-08-08-2026.csv
    CF-CA-equities-BAJAJFINSV-09-Aug-2026.csv
    """

    name = os.path.splitext(filename)[0]

    prefix = "CF-CA-equities-"

    if not name.startswith(prefix):
        return None

    remaining = name[len(prefix):]

    # Everything before the date portion
    ticker = re.split(
        r"-\d{2}-\d{2}-\d{4}",
        remaining
    )[0]

    # If date is in format 09-Aug-2026
    if ticker == remaining:
        ticker = re.split(
            r"-\d{2}-[A-Za-z]{3}-\d{4}",
            remaining
        )[0]

    return ticker


def main():

    files = os.listdir(FOLDER)

    renamed = 0
    skipped = 0

    for filename in files:

        if not filename.lower().endswith(".csv"):
            continue

        ticker = extract_ticker(filename)

        if ticker is None:
            print(f"SKIPPED: {filename}")
            skipped += 1
            continue

        new_filename = f"{ticker}.csv"

        old_path = os.path.join(
            FOLDER,
            filename
        )

        new_path = os.path.join(
            FOLDER,
            new_filename
        )

        # Don't overwrite an existing file
        if os.path.exists(new_path) and filename != new_filename:

            print(
                f"CONFLICT: {filename} -> {new_filename}"
            )

            skipped += 1
            continue

        os.rename(
            old_path,
            new_path
        )

        print(
            f"RENAMED: {filename} -> {new_filename}"
        )

        renamed += 1

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"Renamed: {renamed}")
    print(f"Skipped: {skipped}")


if __name__ == "__main__":
    main()