
"""
ROADWATCH AI - ACCIDENT BLACKSPOT ANALYZER

Standalone backend module.
Uses recorded accident data to identify locations
with repeated reported incidents.
"""
import re
import csv
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_FILE = DATA_DIR / "blackspot_incidents.csv"
REPORT_FILE = DATA_DIR / "blackspot_analysis_report.txt"

FIELDS = ["timestamp", "location", "description"]


def initialize_storage():
    """Create the data folder and CSV file if needed."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_FILE.exists():
        with open(DATA_FILE, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()

def normalize_location(location):
    """Normalize location text for consistent grouping."""
    cleaned = " ".join(location.strip().casefold().split())
    return re.sub(r"[^\w\s]", "", cleaned)

def add_incident(location, description):
    """Save one recorded accident incident."""
    location = location.strip()
    description = description.strip()

    if not location:
        raise ValueError("Location cannot be empty.")

    if not description:
        description = "No description provided"

    initialize_storage()

    record = {
        "timestamp": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "location": location,
        "description": description
    }

    with open(DATA_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writerow(record)

    return record


def load_incidents():
    """Load all recorded incidents."""
    initialize_storage()

    with open(DATA_FILE, "r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def analyze_blackspots(minimum_incidents=2):
    """
    Group incidents by normalized location.

    A location is flagged as a repeated-incident location
    when its recorded count reaches the selected threshold.
    """
    if minimum_incidents < 1:
        raise ValueError("Minimum incidents must be at least 1.")

    incidents = load_incidents()
    location_counts = Counter()
    display_names = {}

    for incident in incidents:
        location = incident.get("location", "").strip()

        if not location:
            continue

        key = normalize_location(location)
        location_counts[key] += 1

        if key not in display_names:
            display_names[key] = location

    results = []

    for key, count in location_counts.most_common():
        results.append({
            "location": display_names[key],
            "incident_count": count,
            "status": (
                "REPEATED INCIDENT LOCATION"
                if count >= minimum_incidents
                else "INSUFFICIENT REPEATED RECORDS"
            )
        })

    return results


def generate_report(minimum_incidents=2):
    """Generate and save a text analysis report."""
    incidents = load_incidents()
    results = analyze_blackspots(minimum_incidents)

    repeated = [
        item for item in results
        if item["incident_count"] >= minimum_incidents
    ]

    lines = [
        "=" * 62,
        "ROADWATCH AI - ACCIDENT BLACKSPOT ANALYSIS",
        "=" * 62,
        "",
        f"Report generated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"Total recorded incidents: {len(incidents)}",
        f"Unique recorded locations: {len(results)}",
        f"Repeated-incident locations: {len(repeated)}",
        f"Minimum incident threshold: {minimum_incidents}",
        "",
        "LOCATION ANALYSIS",
        "-" * 62
    ]

    if not results:
        lines.append("No accident records available.")

    for index, item in enumerate(results, start=1):
        lines.extend([
            f"{index}. {item['location']}",
            f"   Recorded incidents: {item['incident_count']}",
            f"   Status: {item['status']}",
            ""
        ])

    lines.extend([
        "-" * 62,
        "IMPORTANT DISCLAIMER:",
        "Results are based only on the incidents entered into",
        "this system. They do not establish actual accident risk.",
        "Use verified historical data for meaningful comparisons.",
        "=" * 62
    ])

    report = "\n".join(lines)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(report, encoding="utf-8")

    return report


def display_menu():
    initialize_storage()

    while True:
        print("\n" + "=" * 55)
        print("       ROADWATCH AI - BLACKSPOT ANALYZER")
        print("=" * 55)
        print("1. Record a new accident")
        print("2. Analyze accident blackspots")
        print("3. View all recorded incidents")
        print("4. Exit")

        choice = input("\nEnter your choice (1-4): ").strip()

        if choice == "1":
            location = input("Enter accident location: ").strip()
            description = input("Describe the incident: ").strip()

            try:
                record = add_incident(location, description)
                print("\nAccident record saved successfully!")
                print("Location:", record["location"])
                print("Time:", record["timestamp"])
            except ValueError as error:
                print("Error:", error)

        elif choice == "2":
            while True:
                raw_threshold = input(
                    "Minimum incidents to flag a location (default 2): "
                ).strip()

                if not raw_threshold:
                    threshold = 2
                    break

                try:
                    threshold = int(raw_threshold)

                    if threshold < 1:
                        print("Invalid input. Please enter a positive number.")
                        continue

                    break

                except ValueError:
                    print("Invalid input. Please enter a valid whole number.")

            print("\n" + generate_report(threshold))
            print("\nReport saved to:", REPORT_FILE)
        elif choice == "3":
            incidents = load_incidents()

            if not incidents:
                print("\nNo incidents recorded yet.")
            else:
                print("\nRECORDED ACCIDENTS")
                for index, item in enumerate(incidents, start=1):
                    print(f"\n{index}. {item['location']}")
                    print("   Time:", item["timestamp"])
                    print("   Details:", item["description"])

        elif choice == "4":
            print("\nThank you for using RoadWatch AI!")
            break

        else:
            print("\nInvalid choice. Please enter 1, 2, 3 or 4.")


if __name__ == "__main__":
    display_menu()
