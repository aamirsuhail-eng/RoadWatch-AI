
"""
ROADWATCH AI - EMERGENCY CALL ASSISTANT
Helps bystanders prepare information for emergency services.
"""

TRANSLATIONS = {
    "English": {
        "title": "ROADWATCH AI - EMERGENCY CALL ASSISTANT",
        "emergency": "EMERGENCY: ROAD ACCIDENT",
        "location": "Accident location",
        "vehicles": "Vehicles involved",
        "injuries": "Visible injuries",
        "hazards": "Additional hazards",
        "unknown": "Not sure / Unknown",
        "call": "Call 112 (India) immediately.",
        "script": "Tell the emergency operator:",
        "closing": "Stay safe and follow the operator's instructions.",
        "disclaimer": "This report contains user-provided information. Verify details before sharing."
    },
    "Kannada": {
        "title": "ROADWATCH AI - ತುರ್ತು ಕರೆ ಸಹಾಯಕ",
        "emergency": "ತುರ್ತು ಪರಿಸ್ಥಿತಿ: ರಸ್ತೆ ಅಪಘಾತ",
        "location": "ಅಪಘಾತದ ಸ್ಥಳ",
        "vehicles": "ಅಪಘಾತದಲ್ಲಿ ಭಾಗಿಯಾದ ವಾಹನಗಳು",
        "injuries": "ಕಾಣುವ ಗಾಯಗಳು",
        "hazards": "ಇತರೆ ಅಪಾಯಗಳು",
        "unknown": "ತಿಳಿದಿಲ್ಲ",
        "call": "ತಕ್ಷಣ 112ಕ್ಕೆ ಕರೆ ಮಾಡಿ.",
        "script": "ತುರ್ತು ಸೇವೆಯ ಸಿಬ್ಬಂದಿಗೆ ಈ ಮಾಹಿತಿಯನ್ನು ತಿಳಿಸಿ:",
        "closing": "ಸುರಕ್ಷಿತವಾಗಿರಿ ಮತ್ತು ಸಿಬ್ಬಂದಿಯ ಸೂಚನೆಗಳನ್ನು ಪಾಲಿಸಿ.",
        "disclaimer": "ಈ ವರದಿಯು ಬಳಕೆದಾರರು ನೀಡಿದ ಮಾಹಿತಿಯನ್ನು ಒಳಗೊಂಡಿದೆ. ಹಂಚಿಕೊಳ್ಳುವ ಮೊದಲು ಪರಿಶೀಲಿಸಿ."
    },
    "Hindi": {
        "title": "ROADWATCH AI - आपातकालीन कॉल सहायक",
        "emergency": "आपातकाल: सड़क दुर्घटना",
        "location": "दुर्घटना का स्थान",
        "vehicles": "दुर्घटना में शामिल वाहन",
        "injuries": "दिखाई देने वाली चोटें",
        "hazards": "अन्य खतरे",
        "unknown": "पता नहीं",
        "call": "तुरंत 112 पर कॉल करें।",
        "script": "आपातकालीन ऑपरेटर को यह जानकारी दें:",
        "closing": "सुरक्षित रहें और ऑपरेटर के निर्देशों का पालन करें।",
        "disclaimer": "इस रिपोर्ट में उपयोगकर्ता द्वारा दी गई जानकारी है। साझा करने से पहले जाँच करें।"
    }
}


def generate_emergency_report(
    location,
    vehicles,
    injuries,
    hazards,
    language="English"
):
    """Generate a structured emergency report."""

    if language not in TRANSLATIONS:
        language = "English"

    labels = TRANSLATIONS[language]

    details = {
        "location": location.strip() or labels["unknown"],
        "vehicles": vehicles.strip() or labels["unknown"],
        "injuries": injuries.strip() or labels["unknown"],
        "hazards": hazards.strip() or labels["unknown"]
    }

    report = [
        "=" * 58,
        labels["title"],
        "=" * 58,
        "",
        labels["emergency"],
        "",
        labels["script"],
        "",
        f"{labels['location']}: {details['location']}",
        f"{labels['vehicles']}: {details['vehicles']}",
        f"{labels['injuries']}: {details['injuries']}",
        f"{labels['hazards']}: {details['hazards']}",
        "",
        labels["call"],
        labels["closing"],
        "",
        labels["disclaimer"],
        "=" * 58
    ]

    return "\n".join(report)


def display_emergency_assistant():
    print("\nSelect language:")
    print("1. English")
    print("2. Kannada")
    print("3. Hindi")

    choice = input("Enter choice (1-3): ").strip()

    languages = {
        "1": "English",
        "2": "Kannada",
        "3": "Hindi"
    }

    language = languages.get(choice, "English")

    print("\n--- ENTER ACCIDENT DETAILS ---")

    location = input("Accident location: ")
    vehicles = input("Number/type of vehicles involved: ")
    injuries = input("Visible injuries (or unknown): ")
    hazards = input("Other hazards (fire, fuel leak, traffic, etc.): ")

    report = generate_emergency_report(
        location,
        vehicles,
        injuries,
        hazards,
        language
    )

    print("\n" + report)

    save = input("\nSave this report to a text file? (y/n): ").strip().lower()

    if save == "y":
        with open("emergency_report.txt", "w", encoding="utf-8") as file:
            file.write(report)
        print("Report saved as emergency_report.txt")


if __name__ == "__main__":
    display_emergency_assistant()
