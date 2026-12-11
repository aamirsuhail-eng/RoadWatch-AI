
"""
RoadWatchAI - First Responder Guidance System
Provides basic accident-scene safety guidance in three languages.
"""

GUIDANCE = {
    "English": [
        {
            "title": "1. Ensure Scene Safety",
            "message": "Stay away from moving traffic, fire, leaking fuel and electrical hazards. Do not put yourself in danger."
        },
        {
            "title": "2. Call Emergency Services",
            "message": "Call 112 in India. Give the exact accident location, number of vehicles involved and visible injuries."
        },
        {
            "title": "3. Check the Injured Person",
            "message": "If the scene is safe, check whether the person responds and is breathing normally. Follow the emergency operator's instructions."
        },
        {
            "title": "4. Avoid Unnecessary Movement",
            "message": "Do not move an injured person unless there is immediate danger. Do not remove a motorcyclist's helmet."
        },
        {
            "title": "5. Provide Reassurance",
            "message": "Stay with the injured person if it is safe. Keep them comfortable and protected from extreme weather. Do not give food or drink."
        },
        {
            "title": "6. Wait for Trained Responders",
            "message": "Give responders the information you observed. Do not attempt treatment beyond your training."
        }
    ],

    "Kannada": [
        {
            "title": "1. ಅಪಘಾತ ಸ್ಥಳದ ಸುರಕ್ಷತೆ",
            "message": "ಚಲಿಸುವ ವಾಹನಗಳು, ಬೆಂಕಿ, ಇಂಧನ ಸೋರಿಕೆ ಮತ್ತು ವಿದ್ಯುತ್ ಅಪಾಯಗಳಿಂದ ದೂರವಿರಿ. ನಿಮ್ಮ ಸುರಕ್ಷತೆಗೆ ಅಪಾಯವಾಗದಂತೆ ನೋಡಿಕೊಳ್ಳಿ."
        },
        {
            "title": "2. ತುರ್ತು ಸಹಾಯಕ್ಕೆ ಕರೆ ಮಾಡಿ",
            "message": "ಭಾರತದಲ್ಲಿ 112ಕ್ಕೆ ಕರೆ ಮಾಡಿ. ಅಪಘಾತದ ನಿಖರ ಸ್ಥಳ, ವಾಹನಗಳ ಸಂಖ್ಯೆ ಮತ್ತು ಕಾಣುವ ಗಾಯಗಳ ಬಗ್ಗೆ ತಿಳಿಸಿ."
        },
        {
            "title": "3. ಗಾಯಗೊಂಡ ವ್ಯಕ್ತಿಯನ್ನು ಪರಿಶೀಲಿಸಿ",
            "message": "ಸ್ಥಳ ಸುರಕ್ಷಿತವಾಗಿದ್ದರೆ ವ್ಯಕ್ತಿ ಪ್ರತಿಕ್ರಿಯಿಸುತ್ತಾರೆಯೇ ಮತ್ತು ಸಾಮಾನ್ಯವಾಗಿ ಉಸಿರಾಡುತ್ತಿದ್ದಾರೆಯೇ ಎಂದು ಗಮನಿಸಿ. ತುರ್ತು ಸೇವೆಯ ಸಿಬ್ಬಂದಿಯ ಸೂಚನೆಗಳನ್ನು ಪಾಲಿಸಿ."
        },
        {
            "title": "4. ಅನಗತ್ಯವಾಗಿ ಸ್ಥಳಾಂತರಿಸಬೇಡಿ",
            "message": "ತಕ್ಷಣದ ಅಪಾಯವಿದ್ದರೆ ಮಾತ್ರ ಗಾಯಗೊಂಡ ವ್ಯಕ್ತಿಯನ್ನು ಸ್ಥಳಾಂತರಿಸಿ. ಬೈಕ್ ಸವಾರರ ಹೆಲ್ಮೆಟ್ ತೆಗೆದುಹಾಕಬೇಡಿ."
        },
        {
            "title": "5. ಧೈರ್ಯ ತುಂಬಿರಿ",
            "message": "ಸುರಕ್ಷಿತವಾಗಿದ್ದರೆ ಗಾಯಗೊಂಡ ವ್ಯಕ್ತಿಯ ಜೊತೆ ಇರಿ. ಅವರಿಗೆ ಆರಾಮವಾಗಿರುವಂತೆ ಮತ್ತು ಹವಾಮಾನದಿಂದ ರಕ್ಷಣೆ ಸಿಗುವಂತೆ ನೋಡಿಕೊಳ್ಳಿ. ಆಹಾರ ಅಥವಾ ಪಾನೀಯ ನೀಡಬೇಡಿ."
        },
        {
            "title": "6. ತಜ್ಞರಿಗಾಗಿ ಕಾಯಿರಿ",
            "message": "ನೀವು ಗಮನಿಸಿದ ಮಾಹಿತಿಯನ್ನು ರಕ್ಷಣಾ ಸಿಬ್ಬಂದಿಗೆ ತಿಳಿಸಿ. ನಿಮ್ಮ ತರಬೇತಿಯ ಮಿತಿಯನ್ನು ಮೀರಿದ ಚಿಕಿತ್ಸೆ ನೀಡಬೇಡಿ."
        }
    ],

    "Hindi": [
        {
            "title": "1. दुर्घटनास्थल को सुरक्षित रखें",
            "message": "चलते वाहनों, आग, ईंधन के रिसाव और बिजली के खतरों से दूर रहें। अपनी सुरक्षा को खतरे में न डालें।"
        },
        {
            "title": "2. आपातकालीन सहायता बुलाएँ",
            "message": "भारत में 112 पर कॉल करें। दुर्घटना का सही स्थान, वाहनों की संख्या और दिखाई देने वाली चोटों की जानकारी दें।"
        },
        {
            "title": "3. घायल व्यक्ति की स्थिति देखें",
            "message": "यदि स्थान सुरक्षित है, तो देखें कि व्यक्ति प्रतिक्रिया दे रहा है और सामान्य रूप से साँस ले रहा है या नहीं। आपातकालीन ऑपरेटर के निर्देशों का पालन करें।"
        },
        {
            "title": "4. अनावश्यक रूप से न हिलाएँ",
            "message": "घायल व्यक्ति को तभी हटाएँ जब तत्काल खतरा हो। मोटरसाइकिल सवार का हेलमेट न हटाएँ।"
        },
        {
            "title": "5. घायल व्यक्ति को भरोसा दिलाएँ",
            "message": "यदि सुरक्षित हो तो घायल व्यक्ति के पास रहें। उसे आरामदायक रखें और मौसम से बचाएँ। खाने या पीने के लिए कुछ न दें।"
        },
        {
            "title": "6. प्रशिक्षित बचावकर्मियों की प्रतीक्षा करें",
            "message": "आपने जो देखा है उसकी जानकारी बचावकर्मियों को दें। अपने प्रशिक्षण से बाहर जाकर उपचार करने की कोशिश न करें।"
        }
    ]
}


def get_guidance(language="English"):
    """Return accident first-responder guidance in the selected language."""
    return GUIDANCE.get(language, GUIDANCE["English"])


def display_guidance(language="English"):
    """Display guidance in the terminal."""
    print("\n" + "=" * 55)
    print("       ROADWATCH AI - FIRST RESPONDER GUIDANCE")
    print("=" * 55)

    for step in get_guidance(language):
        print("\n" + step["title"])
        print(step["message"])

    print("\n" + "=" * 55)
    print("Emergency number: 112 (India)")
    print("Basic guidance only - follow trained emergency responders.")
    print("=" * 55)


if __name__ == "__main__":
    display_guidance("English")
