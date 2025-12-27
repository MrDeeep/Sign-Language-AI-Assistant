import pyttsx3
import threading

def _speak_worker(text):
    """
    Internal function: This actually runs the voice engine.
    It blocks execution, so we only run it inside a thread.
    """
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 150) # Speed
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print(f"Voice Error: {e}")

def speak_text(text):
    """
    Main function: Call this from your main script.
    It creates a background thread so the camera never freezes.
    """
    if text.strip() != "":
        # We start a new thread that targets the worker function above
        t = threading.Thread(target=_speak_worker, args=(text,))
        t.start()