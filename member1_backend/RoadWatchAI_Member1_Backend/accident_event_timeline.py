
import csv
import os
from datetime import datetime
from pathlib import Path

# --------------------------------------------------
# ROADWATCH AI - ACCIDENT EVENT TIMELINE
# --------------------------------------------------

DATA_DIR = Path("data")
CSV_FILE = DATA_DIR / "accident_events.csv"
REPORT_FILE = DATA_DIR / "accident_timeline_report.txt"

FIELDS = ["timestamp", "event_type", "description"]


def initialize_storage():
    """Create the data directory and CSV file if needed."""
    DATA_DIR.mkdir(exist_ok=True)

    if not CSV_FILE.exists():
        with open(CSV_FILE, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()


def record_event(event_type, description):
    """Record an event with its current timestamp."""
    event_type = event_type.strip()
    description = description.strip()

    if not event_type or not description:
        raise ValueError("Event type and description cannot be empty.")

    initialize_storage()

    event = {
        "timestamp": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "event_type": event_type,
        "description": description
    }

    with open(CSV_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writerow(event)

    return event


def load_events():
    """Load all recorded events."""
    initialize_storage()

    with open(CSV_FILE, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return list(reader)


def get_timeline():
    """Return events arranged from earliest to latest."""
    events = load_events()

    events.sort(
        key=lambda event: datetime.fromisoformat(event["timestamp"])
    )

    return events


def generate_report():
    """Generate a chronological accident event report."""
    events = get_timeline()

    lines = [
        "=" * 62,
        "ROADWATCH AI - ACCIDENT EVENT TIMELINE",
        "=" * 62,
        "",
        f"Report generated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"Total recorded events: {len(events)}",
        "",
        "CHRONOLOGICAL EVENT HISTORY",
        "-" * 62
    ]

    if not events:
        lines.append("No events have been recorded yet.")
    else:
        for index, event in enumerate(events, start=1):
            lines.extend([
                f"{index}. {event['event_type']}",
                f"   Time: {event['timestamp']}",
                f"   Details: {event['description']}",
                ""
            ])

    lines.extend([
        "-" * 62,
        "NOTE: Events in this report are manually recorded.",
        "They are not automatically detected or verified by the system.",
        "=" * 62
    ])

    report = "\n".join(lines)

    DATA_DIR.mkdir(exist_ok=True)
    REPORT_FILE.write_text(report, encoding="utf-8")

    print("\n" + report)
    print(f"\nReport saved to: {REPORT_FILE.resolve()}")


def view_events():
    """Display all events in chronological order."""
    events = get_timeline()

    print("\n" + "=" * 62)
    print("ROADWATCH AI - RECORDED EVENT HISTORY")
    print("=" * 62)

    if not events:
        print("No events recorded yet.")
        return

    for index, event in enumerate(events, start=1):
        print(f"\n{index}. {event['event_type']}")
        print(f"   Time: {event['timestamp']}")
        print(f"   Details: {event['description']}")


def display_menu():
    initialize_storage()

    while True:
        print("\n" + "=" * 55)
        print("       ROADWATCH AI - ACCIDENT EVENT TIMELINE")
        print("=" * 55)
        print("1. Record a new event")
        print("2. View chronological event timeline")
        print("3. Generate timeline report")
        print("4. Exit")

        choice = input("\nEnter your choice (1-4): ").strip()

        if choice == "1":
            print("\n--- RECORD NEW EVENT ---")

            event_type = input("Enter event type: ")
            description = input("Describe the event: ")

            try:
                event = record_event(event_type, description)
                print("\nEvent recorded successfully!")
                print(f"Type: {event['event_type']}")
                print(f"Timestamp: {event['timestamp']}")
            except ValueError as error:
                print(f"\nError: {error}")

        elif choice == "2":
            view_events()

        elif choice == "3":
            generate_report()

        elif choice == "4":
            print("\nThank you for using RoadWatch AI!")
            break

        else:
            print("\nInvalid choice. Please enter 1, 2, 3, or 4.")


if __name__ == "__main__":
    display_menu()
