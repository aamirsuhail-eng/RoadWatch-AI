import requests
import time
from geopy.distance import geodesic


# ==========================================
# OVERPASS API SERVERS
# ==========================================

OVERPASS_SERVERS = [
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter"
]


# ==========================================
# FIND NEARBY HOSPITALS
# ==========================================

def find_nearby_hospitals(latitude, longitude, radius=5000):

    latitude = float(latitude)
    longitude = float(longitude)

    if not (-90 <= latitude <= 90):
        raise ValueError("Invalid latitude.")

    if not (-180 <= longitude <= 180):
        raise ValueError("Invalid longitude.")

    query = f"""
    [out:json][timeout:30];
    (
      node["amenity"="hospital"](around:{radius},{latitude},{longitude});
      way["amenity"="hospital"](around:{radius},{latitude},{longitude});
      relation["amenity"="hospital"](around:{radius},{latitude},{longitude});
    );
    out center tags;
    """

    headers = {
        "User-Agent": "RoadWatchAI/1.0",
        "Accept": "application/json"
    }

    response_data = None

    # Try alternative servers if one is unavailable
    for server in OVERPASS_SERVERS:

        try:
            print(f"\nConnecting to: {server}")

            response = requests.post(
                server,
                data={"data": query},
                headers=headers,
                timeout=12
            )

            response.raise_for_status()

            response_data = response.json()

            print("Hospital server connected successfully!")
            break

        except requests.RequestException as error:
            print("Server unavailable:", error)

        except ValueError as error:
            print("Invalid server response:", error)

        time.sleep(1)

    if response_data is None:
        print("\nAll hospital servers are unavailable.")
        print("Please try again later.")
        return []

    # ==========================================
    # PROCESS HOSPITAL INFORMATION
    # ==========================================

    hospitals = []

    for element in response_data.get("elements", []):

        tags = element.get("tags", {})

        name = tags.get("name", "Unnamed Hospital")

        # Get coordinates for nodes, ways and relations
        if element["type"] == "node":

            hospital_lat = element.get("lat")
            hospital_lon = element.get("lon")

        else:

            center = element.get("center", {})

            hospital_lat = center.get("lat")
            hospital_lon = center.get("lon")

        if hospital_lat is None or hospital_lon is None:
            continue

        # Calculate straight-line distance
        distance = geodesic(
            (latitude, longitude),
            (hospital_lat, hospital_lon)
        ).kilometers

        hospital = {
            "name": name,
            "latitude": hospital_lat,
            "longitude": hospital_lon,
            "distance_km": round(distance, 2)
        }

        hospitals.append(hospital)

    # Sort hospitals by nearest distance
    hospitals.sort(key=lambda hospital: hospital["distance_km"])

    # ==========================================
    # DISPLAY RESULTS
    # ==========================================

    print("\n====================================")
    print("         NEARBY HOSPITALS")
    print("====================================")

    if not hospitals:

        print("No hospitals found in this area.")

    else:

        for index, hospital in enumerate(
            hospitals[:5], start=1
        ):

            print(f"\n{index}. {hospital['name']}")

            print(
                f"   Distance: {hospital['distance_km']} km"
            )

            print(
                f"   Latitude: {hospital['latitude']}"
            )

            print(
                f"   Longitude: {hospital['longitude']}"
            )

    print("\nHospital search completed successfully!")

    return hospitals[:5]


# ==========================================
# TESTING
# ==========================================

if __name__ == "__main__":

    test_latitude = 14.4644
    test_longitude = 75.9218

    results = find_nearby_hospitals(
        test_latitude,
        test_longitude
    )

    print("\nFINAL HOSPITAL LIST")

    for hospital in results:

        print(
            f"{hospital['name']} - "
            f"{hospital['distance_km']} km"
        )
