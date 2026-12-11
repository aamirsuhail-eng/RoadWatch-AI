
from pathlib import Path
from datetime import datetime
import html

# ================================================
# ROADWATCH AI - ACCIDENT IMPACT ZONE VISUALIZER
# ================================================

OUTPUT_DIR = Path("data/impact_zone_reports")


def get_positive_number(prompt):
    while True:
        try:
            value = float(input(prompt))

            if value <= 0:
                print("Please enter a value greater than zero.")
                continue

            return value

        except ValueError:
            print("Invalid input. Enter a numeric value.")


def collect_accident_details():
    print("\n--- ACCIDENT DETAILS ---")

    location = input("Enter accident location: ").strip()

    while not location:
        print("Location cannot be empty.")
        location = input("Enter accident location: ").strip()

    impact_radius = get_positive_number(
        "Enter impact-zone radius (metres): "
    )

    caution_radius = get_positive_number(
        "Enter caution-zone radius (metres): "
    )

    observation_radius = get_positive_number(
        "Enter outer observation-zone radius (metres): "
    )

    if not (
        impact_radius < caution_radius < observation_radius
    ):
        raise ValueError(
            "Radii must increase in this order: "
            "impact < caution < observation."
        )

    return {
        "location": location,
        "impact": impact_radius,
        "caution": caution_radius,
        "observation": observation_radius,
        "timestamp": datetime.now().astimezone().isoformat(
            timespec="seconds"
        )
    }


def generate_svg(details):
    """Create a schematic SVG showing three concentric zones."""

    width = 800
    height = 650
    center_x = 400
    center_y = 340

    # Scale all radii proportionally to fit the diagram.
    scale = 230 / details["observation"]

    impact = details["impact"] * scale
    caution = details["caution"] * scale
    observation = details["observation"] * scale

    safe_location = html.escape(details["location"])

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg"
        width="{width}" height="{height}"
        viewBox="0 0 {width} {height}">

        <rect width="100%" height="100%" fill="#f8fafc"/>

        <text x="400" y="42" text-anchor="middle"
            font-size="25" font-weight="bold"
            fill="#172554">
            ROADWATCH AI - IMPACT ZONE
        </text>

        <text x="400" y="75" text-anchor="middle"
            font-size="15" fill="#475569">
            Location: {safe_location}
        </text>

        <circle cx="{center_x}" cy="{center_y}"
            r="{observation}" fill="#facc15"
            fill-opacity="0.30" stroke="#ca8a04"
            stroke-width="2"/>

        <circle cx="{center_x}" cy="{center_y}"
            r="{caution}" fill="#fb923c"
            fill-opacity="0.45" stroke="#ea580c"
            stroke-width="2"/>

        <circle cx="{center_x}" cy="{center_y}"
            r="{impact}" fill="#ef4444"
            fill-opacity="0.60" stroke="#b91c1c"
            stroke-width="2"/>

        <circle cx="{center_x}" cy="{center_y}"
            r="9" fill="#7f1d1d"/>

        <text x="400" y="345" text-anchor="middle"
            font-size="12" font-weight="bold"
            fill="white">ACCIDENT</text>

        <text x="400" y="620" text-anchor="middle"
            font-size="13" fill="#475569">
            Schematic visualization - not a real geographic map
        </text>

        <g font-size="15" font-weight="bold">
            <text x="400" y="{center_y - observation - 12}"
                text-anchor="middle" fill="#854d0e">
                OBSERVATION ZONE
            </text>
        </g>

        <g font-size="14" fill="#9a3412">
            <text x="400" y="{center_y - caution - 12}"
                text-anchor="middle">
                CAUTION ZONE
            </text>
        </g>

        <g font-size="13" fill="#991b1b">
            <text x="400" y="{center_y - impact - 12}"
                text-anchor="middle">
                IMPACT ZONE
            </text>
        </g>

        <g font-size="14" fill="#334155">
            <text x="40" y="525">
                Impact radius: {details["impact"]:.1f} m
            </text>
            <text x="40" y="550">
                Caution radius: {details["caution"]:.1f} m
            </text>
            <text x="40" y="575">
                Observation radius: {details["observation"]:.1f} m
            </text>
        </g>

    </svg>"""

    return svg


def save_visualization(details):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    filename = (
        "impact_zone_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".svg"
    )

    output_path = OUTPUT_DIR / filename

    svg = generate_svg(details)
    output_path.write_text(svg, encoding="utf-8")

    return output_path


def display_menu():
    while True:
        print("\n" + "=" * 55)
        print("       ROADWATCH AI - IMPACT ZONE VISUALIZER")
        print("=" * 55)
        print("1. Generate accident impact-zone visualization")
        print("2. Exit")

        choice = input("\nEnter your choice (1-2): ").strip()

        if choice == "1":
            try:
                details = collect_accident_details()
                output_path = save_visualization(details)

                print("\nImpact-zone visualization generated!")
                print(f"Location: {details['location']}")
                print(f"Saved to: {output_path.resolve()}")

            except ValueError as error:
                print(f"\nError: {error}")

        elif choice == "2":
            print("\nThank you for using RoadWatch AI!")
            break

        else:
            print("\nInvalid choice. Please enter 1 or 2.")


if __name__ == "__main__":
    display_menu()
